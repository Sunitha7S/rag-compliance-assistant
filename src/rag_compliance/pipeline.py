"""The pipeline that ties durable storage, retrieval and generation together."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_document
from .config import Settings
from .docstore import SqliteDocumentStore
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
        self.settings.raise_if_invalid()

        self.embedder = build_embedder(
            self.settings.embedding_provider,
            model=self.settings.embedding_model,
            dim=self.settings.embedding_dim,
            api_key=self.settings.embedding_api_key,
            api_base_url=self.settings.embedding_api_base_url,
            device=self.settings.embedding_device,
            cache=self.settings.embedding_cache,
            strict=self.settings.embedding_strict,
        )
        self.embedder_info = self.embedder.describe()

        self.docstore = SqliteDocumentStore(self.settings.db_path)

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
            docstore=self.docstore,
            config=RetrievalConfig(
                top_k=self.settings.top_k,
                candidate_k=self.settings.candidate_k,
                rrf_k=self.settings.rrf_k,
            ),
        )

        self.answerer = answerer or self._default_answerer()
        logger.info(
            "pipeline ready embedder=%s/%s(dim=%d, semantic=%s) store=%s answerer=%s",
            self.embedder_info.provider,
            self.embedder_info.model,
            self.embedder_info.dim,
            self.embedder_info.semantic,
            self.store_name,
            self.answerer.name,
        )
        if self.embedder_info.fallback_reason:
            logger.warning(
                "EMBEDDING FALLBACK ACTIVE (%s): retrieval is lexical, not semantic",
                self.embedder_info.fallback_reason,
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

    def restore(self) -> int:
        """Rebuild the derived indexes from durable storage.

        This is what makes a restart transparent: everything previously ingested,
        including documents added over the API, is searchable again without
        re-supplying it.
        """
        started = time.monotonic()
        count = self.retriever.rebuild()
        if count:
            logger.info("restored %d chunks from %s in %.2fs",
                        count, self.settings.db_path, time.monotonic() - started)
        return count

    def ingest_text(self, doc_id: str, text: str, source_url: str | None = None) -> int:
        if len(text) > self.settings.max_document_chars:
            raise ValueError(
                f"document exceeds {self.settings.max_document_chars} characters"
            )
        chunks = chunk_document(
            doc_id,
            text,
            max_words=self.settings.chunk_max_words,
            overlap_words=self.settings.chunk_overlap_words,
            source_url=source_url,
        )
        # Replace rather than append, so re-ingesting an edited document cannot
        # leave stale chunks from the previous version behind.
        self.retriever.delete_document(doc_id)
        return self.retriever.index(chunks)

    def delete_document(self, doc_id: str) -> int:
        return self.retriever.delete_document(doc_id)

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
        stats: dict[str, object] = {
            "chunks_indexed": len(self.retriever),
            "documents": len(self.docstore.document_ids()),
            "embedder": self.embedder_info.to_dict(),
            "store": self.store_name,
            "answerer": self.answerer.name,
            "db_path": self.settings.db_path,
        }
        cache_stats = getattr(self.embedder, "stats", None)
        if callable(cache_stats):
            stats["embedding_cache"] = cache_stats()
        return stats
