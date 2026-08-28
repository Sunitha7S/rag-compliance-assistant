"""Vector storage.

``InMemoryVectorStore`` is the default and is what CI runs against. ``QdrantVectorStore``
implements the same protocol for deployments that need persistence and
approximate search. Both are addressed through :class:`VectorStore` so the
retriever never learns which one it is talking to.
"""

from __future__ import annotations

from typing import Protocol, Sequence

from .embeddings import cosine
from .models import Chunk


class VectorStore(Protocol):
    """Minimal contract the retriever depends on."""

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        ...

    def search(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        ...

    def get(self, chunk_id: str) -> Chunk | None:
        ...

    def __len__(self) -> int:
        ...


class InMemoryVectorStore:
    """Exact brute-force cosine search.

    Exact rather than approximate on purpose: at evaluation-corpus scale the
    linear scan is fast enough, and it removes ANN recall as a confounder when
    measuring whether a retrieval change actually helped.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        for chunk, vector in zip(chunks, vectors):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = list(vector)

    def search(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        scored = [
            (chunk_id, cosine(vector, stored)) for chunk_id, stored in self._vectors.items()
        ]
        # Tie-break on chunk_id so ordering is deterministic across runs; an
        # unstable sort here would make retrieval metrics jitter between runs.
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks.values())


class QdrantVectorStore:
    """Qdrant-backed store used by the Docker Compose deployment.

    Imported lazily so the package stays installable without the client.
    """

    def __init__(self, url: str, collection: str, dim: int) -> None:
        from qdrant_client import QdrantClient  # noqa: PLC0415
        from qdrant_client.models import Distance, VectorParams  # noqa: PLC0415

        self._client = QdrantClient(url=url)
        self._collection = collection
        self._chunks: dict[str, Chunk] = {}

        existing = {c.name for c in self._client.get_collections().collections}
        if collection not in existing:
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

        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            self._chunks[chunk.chunk_id] = chunk
            points.append(
                PointStruct(id=i, vector=list(vector), payload=chunk.to_dict())
            )
        if points:
            self._client.upsert(collection_name=self._collection, points=points)

    def search(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        hits = self._client.search(
            collection_name=self._collection, query_vector=list(vector), limit=top_k
        )
        return [(hit.payload["chunk_id"], float(hit.score)) for hit in hits]

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)
