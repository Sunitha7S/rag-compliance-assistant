"""Vector storage.

Vectors are a *derived* index, not a source of truth: chunk text lives in the
document store (:mod:`rag_compliance.docstore`) and both backends here hold only
ids and vectors. That is what removes the orphaned-vector failure mode — a
vector whose text no one can resolve is now impossible, because the retriever
resolves every hit against the document store.

``InMemoryVectorStore`` is the default and what CI runs. ``QdrantVectorStore``
implements the same protocol for deployments needing persistence and ANN search.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

from .embeddings import cosine
from .models import Chunk

# Qdrant point ids must be unsigned ints or UUIDs, so chunk ids are hashed into
# a stable 63-bit integer. Stability is the point: re-ingesting a document must
# overwrite its own points rather than appending duplicates, which is what an
# enumerate()-based id would do on every call.
_ID_MASK = (1 << 63) - 1


def qdrant_point_id(chunk_id: str) -> int:
    digest = hashlib.blake2b(chunk_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & _ID_MASK


class VectorStore(Protocol):
    """Minimal contract the retriever depends on."""

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...
    def search(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]: ...
    def delete(self, chunk_ids: Sequence[str]) -> None: ...
    def clear(self) -> None: ...
    def __len__(self) -> int: ...


class InMemoryVectorStore:
    """Exact brute-force cosine search.

    Exact rather than approximate on purpose: at evaluation-corpus scale a linear
    scan is fast enough, and it keeps ANN recall from becoming a confounder when
    measuring whether a retrieval change actually helped.
    """

    def __init__(self) -> None:
        self._vectors: dict[str, list[float]] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._vectors[chunk.chunk_id] = list(vector)

    def search(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        scored = [(cid, cosine(vector, v)) for cid, v in self._vectors.items()]
        # Tie-break on id so ranking is deterministic; an unstable sort would
        # make retrieval metrics jitter between runs.
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for chunk_id in chunk_ids:
            self._vectors.pop(chunk_id, None)

    def clear(self) -> None:
        self._vectors.clear()


class QdrantVectorStore:
    """Qdrant-backed store used by the Docker Compose deployment."""

    def __init__(self, url: str, collection: str, dim: int, timeout: float = 10.0) -> None:
        from qdrant_client import QdrantClient  # noqa: PLC0415
        from qdrant_client.models import Distance, VectorParams  # noqa: PLC0415

        self._client = QdrantClient(url=url, timeout=timeout)
        self._collection = collection
        self._dim = dim

        existing = {c.name for c in self._client.get_collections().collections}
        if collection not in existing:
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        else:
            # A dimension change (switching embedding provider) makes existing
            # vectors meaningless and searches would fail on shape. Rebuild
            # rather than serve nonsense.
            info = self._client.get_collection(collection)
            current = info.config.params.vectors.size
            if current != dim:
                self._client.delete_collection(collection)
                self._client.create_collection(
                    collection_name=collection,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )

    def __len__(self) -> int:
        return int(self._client.count(self._collection, exact=True).count)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        from qdrant_client.models import PointStruct  # noqa: PLC0415

        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return

        points = [
            PointStruct(
                id=qdrant_point_id(chunk.chunk_id),
                vector=list(vector),
                # Only the id is stored; text lives in the document store.
                payload={"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id},
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=self._collection, points=points, wait=True)

    def search(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        hits = self._client.query_points(
            collection_name=self._collection, query=list(vector), limit=top_k
        ).points
        return [(hit.payload["chunk_id"], float(hit.score)) for hit in hits]

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        self._client.delete(
            collection_name=self._collection,
            points_selector=[qdrant_point_id(c) for c in chunk_ids],
            wait=True,
        )

    def clear(self) -> None:
        from qdrant_client.models import Distance, VectorParams  # noqa: PLC0415

        self._client.delete_collection(self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
        )
