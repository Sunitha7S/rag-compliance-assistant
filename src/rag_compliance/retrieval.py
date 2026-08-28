"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion.

Why RRF rather than a weighted sum of scores: BM25 scores are unbounded and
corpus-dependent while cosine similarity is bounded in [-1, 1]. Combining them
numerically requires a normalisation that has to be re-tuned per corpus, and it
quietly breaks when one retriever's score distribution shifts. RRF ignores the
score magnitudes and fuses on *rank*, so it needs no tuning and is stable across
corpora. The cost is that it discards score margin, which is why the individual
components are still reported on every result.

Reference: Cormack, Clarke & Buettcher (2009), "Reciprocal Rank Fusion
Outperforms Condorcet and Individual Rank Learning Methods".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .bm25 import BM25Index
from .embeddings import Embedder
from .models import Chunk, ScoredChunk
from .store import InMemoryVectorStore, VectorStore


@dataclass(frozen=True)
class RetrievalConfig:
    """Knobs for the hybrid retriever.

    ``rrf_k`` damps the contribution of low ranks; 60 is the value from the
    original paper and is deliberately not tuned per corpus.
    """

    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    use_bm25: bool = True
    use_dense: bool = True

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if not (self.use_bm25 or self.use_dense):
            raise ValueError("at least one retriever must be enabled")


def reciprocal_rank_fusion(
    rankings: dict[str, Sequence[str]], k: int = 60
) -> dict[str, float]:
    """Fuse several ranked ID lists into one score per ID.

    Each list contributes ``1 / (k + rank)`` with ``rank`` starting at 1, so an
    item ranked first by one retriever and absent from the other still scores
    above an item ranked mid-list by both only when ``k`` is small — which is
    exactly the trade-off ``k`` controls.
    """
    fused: dict[str, float] = {}
    for ids in rankings.values():
        for rank, doc_id in enumerate(ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    """Indexes chunks into both a BM25 index and a vector store, then fuses."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.embedder = embedder
        self.store: VectorStore = store if store is not None else InMemoryVectorStore()
        self.config = config or RetrievalConfig()
        self.bm25 = BM25Index()
        self._chunks: dict[str, Chunk] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    def index(self, chunks: Sequence[Chunk]) -> int:
        """Add chunks to both retrieval paths. Returns the number indexed."""
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.upsert(chunks, vectors)
        for chunk in chunks:
            self.bm25.add(chunk.chunk_id, chunk.text)
            self._chunks[chunk.chunk_id] = chunk
        return len(chunks)

    def retrieve(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        """Return the fused top-k chunks for ``query``."""
        if not query.strip() or not self._chunks:
            return []

        cfg = self.config
        limit = top_k or cfg.top_k
        rankings: dict[str, list[str]] = {}
        components: dict[str, dict[str, float]] = {}

        if cfg.use_bm25:
            hits = self.bm25.search(query, top_k=cfg.candidate_k)
            rankings["bm25"] = [chunk_id for chunk_id, _ in hits]
            for chunk_id, score in hits:
                components.setdefault(chunk_id, {})["bm25"] = score

        if cfg.use_dense:
            vector = self.embedder.embed([query])[0]
            hits = self.store.search(vector, top_k=cfg.candidate_k)
            rankings["dense"] = [chunk_id for chunk_id, _ in hits]
            for chunk_id, score in hits:
                components.setdefault(chunk_id, {})["dense"] = score

        fused = reciprocal_rank_fusion(rankings, k=cfg.rrf_k)

        results: list[ScoredChunk] = []
        for chunk_id, score in sorted(fused.items(), key=lambda p: (-p[1], p[0])):
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            parts = dict(components.get(chunk_id, {}))
            parts["rrf"] = score
            results.append(ScoredChunk(chunk=chunk, score=score, components=parts))
            if len(results) >= limit:
                break
        return results
