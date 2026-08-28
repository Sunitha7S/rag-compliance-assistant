"""The pipeline that ties ingestion, retrieval and generation together."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_document
from .config import Settings
from .embeddings import build_embedder
from .generation import Answerer, ClaudeAnswerer, ExtractiveAnswerer
from .models import Answer
from .retrieval import HybridRetriever, RetrievalConfig
from .store import InMemoryVectorStore, QdrantVectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    documents: int
    chunks: int
    elapsed_s: float


class RagPipeline:
    """Ingest documents, answer questions about them, with citations."""

    def __init__(self, settings: Settings | None = None, answerer: Answerer | None = None) -> None:
        self.settings = settings or Settings.from_env()

        self.embedder = build_embedder(
            prefer_dense=self.settings.prefer_dense, dim=self.settings.embedding_dim
        )
        # Report the backend actually chosen; a silent fallback to hashing would
        # otherwise make a weak benchmark number look like a dense-model result.
        self.embedder_name = type(self.embedder).__name__

        store = (
            QdrantVectorStore(
                url=self.settings.qdrant_url,
                collection=self.settings.qdrant_collection,
                dim=self.embedder.dim,
            )
            if self.settings.qdrant_url
            else InMemoryVectorStore()
        )
        self.store_name = type(store).__name__

        self.retriever = HybridRetriever(
            embedder=self.embedder,
            store=store,
            config=RetrievalConfig(
                top_k=self.settings.top_k,
                candidate_k=self.settings.candidate_k,
                rrf_k=self.settings.rrf_k,
            ),
        )

        self.answerer = answerer or self._default_answerer()
        logger.info(
            "pipeline ready embedder=%s store=%s answerer=%s",
            self.embedder_name,
            self.store_name,
            self.answerer.name,
        )

    def _default_answerer(self) -> Answerer:
        if self.settings.anthropic_api_key:
            try:
                return ClaudeAnswerer(
                    api_key=self.settings.anthropic_api_key,
                    model=self.settings.anthropic_model,
                )
            except Exception:  # noqa: BLE001 - missing SDK must not break startup
                logger.warning("anthropic backend unavailable, using extractive answerer")
        return ExtractiveAnswerer()

    def ingest_text(self, doc_id: str, text: str, source_url: str | None = None) -> int:
        chunks = chunk_document(
            doc_id,
            text,
            max_words=self.settings.chunk_max_words,
            overlap_words=self.settings.chunk_overlap_words,
            source_url=source_url,
        )
        return self.retriever.index(chunks)

    def ingest_directory(self, directory: str | Path | None = None) -> IngestResult:
        """Ingest every ``.txt`` and ``.md`` file in ``directory``."""
        root = Path(directory or self.settings.corpus_dir)
        if not root.exists():
            raise FileNotFoundError(f"corpus directory not found: {root}")

        started = time.monotonic()
        documents = 0
        chunks = 0
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in {".txt", ".md"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            chunks += self.ingest_text(path.stem, text)
            documents += 1

        elapsed = time.monotonic() - started
        logger.info("ingested documents=%d chunks=%d in %.2fs", documents, chunks, elapsed)
        return IngestResult(documents=documents, chunks=chunks, elapsed_s=elapsed)

    def query(self, question: str, top_k: int | None = None) -> Answer:
        contexts = self.retriever.retrieve(question, top_k=top_k)
        return self.answerer.answer(question, contexts)

    def stats(self) -> dict[str, object]:
        return {
            "chunks_indexed": len(self.retriever),
            "embedder": self.embedder_name,
            "embedding_dim": self.embedder.dim,
            "store": self.store_name,
            "answerer": self.answerer.name,
        }
