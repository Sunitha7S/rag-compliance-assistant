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

from collections.abc import Sequence
from dataclasses import dataclass

from .bm25 import BM25Index
from .docstore import DocumentStore, SqliteDocumentStore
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
    """Fuses a BM25 index and a vector store over one durable document store.

    Both indexes are *derived*: the document store owns the chunks, and
    :meth:`rebuild` reconstructs the indexes from it. That is what makes restart
    behaviour consistent — there is one source of truth rather than three
    structures that must be kept in sync by hand.
    """

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore | None = None,
        config: RetrievalConfig | None = None,
        docstore: DocumentStore | None = None,
    ) -> None:
        self.embedder = embedder
        self.store: VectorStore = store if store is not None else InMemoryVectorStore()
        self.docstore: DocumentStore = (
            docstore if docstore is not None else SqliteDocumentStore(":memory:")
        )
        self.config = config or RetrievalConfig()
        self.bm25 = BM25Index()

    def __len__(self) -> int:
        return len(self.docstore)

    def index(self, chunks: Sequence[Chunk]) -> int:
        """Persist chunks, then add them to both retrieval paths."""
        if not chunks:
            return 0
        self.docstore.put(chunks)
        self._index_only(chunks)
        return len(chunks)

    def _index_only(self, chunks: Sequence[Chunk]) -> None:
        """Update the derived indexes without touching durable storage."""
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.upsert(chunks, vectors)
        for chunk in chunks:
            self.bm25.add(chunk.chunk_id, chunk.text)

    def rebuild(self) -> int:
        """Rebuild BM25 and the vector store from the document store.

        Called at startup so a restart restores exactly the state that was
        persisted, including anything added over ``/ingest``. The vector store is
        cleared first, which is also what evicts vectors whose chunks were
        deleted while the process was down.
        """
        self.bm25 = BM25Index()
        self.store.clear()
        chunks = list(self.docstore.iter_chunks())
        if chunks:
            self._index_only(chunks)
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove a document from storage and from both indexes."""
        chunk_ids = (
            self.docstore.chunk_ids_for(doc_id)
            if hasattr(self.docstore, "chunk_ids_for")
            else []
        )
        removed = self.docstore.delete_document(doc_id)
        if removed:
            self.store.delete(chunk_ids)
            # BM25 has no delete; rebuilding it is correct and cheap at this
            # scale. Leaving stale postings would silently retrieve dead ids.
            self.bm25 = BM25Index()
            for chunk in self.docstore.iter_chunks():
                self.bm25.add(chunk.chunk_id, chunk.text)
        return removed

    def retrieve(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        """Return the fused top-k chunks for ``query``."""
        if not query.strip() or len(self.docstore) == 0:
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
            # Resolved against durable storage, so a vector whose chunk has been
            # deleted is skipped rather than surfacing as an empty citation.
            chunk = self.docstore.get(chunk_id)
            if chunk is None:
                continue
            parts = dict(components.get(chunk_id, {}))
            parts["rrf"] = score
            results.append(ScoredChunk(chunk=chunk, score=score, components=parts))
            if len(results) >= limit:
                break
        return results
