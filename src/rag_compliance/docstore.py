"""Durable chunk storage.

The bug this fixes: chunks lived only in per-process dictionaries, so anything
added through ``/ingest`` vanished on restart. Worse, with Qdrant configured the
vectors *did* persist, leaving rows whose text the application could no longer
resolve — orphaned vectors that would surface as empty citations.

The document store is now the single source of truth. Chunks are written here
first; the BM25 index and the vector store are both **derived** and rebuilt from
it at startup. That makes restart behaviour consistent by construction rather
than by remembering to keep three structures in sync.

SQLite is deliberate: it is in the standard library, it is transactional, and a
single file is trivial to mount as a Docker volume.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol

from .models import Chunk

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   TEXT PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    text       TEXT NOT NULL,
    ordinal    INTEGER NOT NULL,
    article    TEXT,
    paragraph  TEXT,
    source_url TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
"""


class DocumentStore(Protocol):
    """Durable storage for chunks."""

    def put(self, chunks: Sequence[Chunk]) -> int: ...
    def get(self, chunk_id: str) -> Chunk | None: ...
    def delete_document(self, doc_id: str) -> int: ...
    def iter_chunks(self) -> Iterator[Chunk]: ...
    def document_ids(self) -> list[str]: ...
    def __len__(self) -> int: ...


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        text=row["text"],
        ordinal=row["ordinal"],
        article=row["article"],
        paragraph=row["paragraph"],
        source_url=row["source_url"],
    )


class SqliteDocumentStore:
    """Transactional chunk storage in a single SQLite file.

    ``check_same_thread=False`` plus an explicit lock, because FastAPI runs sync
    endpoints on a threadpool and the connection is shared across those threads.
    WAL mode lets reads proceed during a write, which matters when an ingest
    lands while queries are being served.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()

        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __len__(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def put(self, chunks: Sequence[Chunk]) -> int:
        """Insert or replace chunks in one transaction."""
        if not chunks:
            return 0
        rows = [
            (c.chunk_id, c.doc_id, c.text, c.ordinal, c.article, c.paragraph, c.source_url)
            for c in chunks
        ]
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO chunks "
                "(chunk_id, doc_id, text, ordinal, article, paragraph, source_url) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def get(self, chunk_id: str) -> Chunk | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
        return _row_to_chunk(row) if row else None

    def delete_document(self, doc_id: str) -> int:
        """Remove every chunk of a document. Returns the number deleted."""
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            return int(cursor.rowcount)

    def chunk_ids_for(self, doc_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchall()
        return [r["chunk_id"] for r in rows]

    def iter_chunks(self) -> Iterator[Chunk]:
        """Stream every chunk in a stable order.

        Ordered by ``(doc_id, ordinal)`` so an index rebuilt from the store is
        byte-for-byte the same across restarts; an unordered scan would let
        BM25 tie-breaking drift between runs.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks ORDER BY doc_id, ordinal"
            ).fetchall()
        for row in rows:
            yield _row_to_chunk(row)

    def document_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT doc_id FROM chunks ORDER BY doc_id"
            ).fetchall()
        return [r["doc_id"] for r in rows]
