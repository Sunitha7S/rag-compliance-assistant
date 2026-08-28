"""Embedding backends.

The default backend is deterministic, offline and dependency-free. That is a
deliberate engineering choice, not a placeholder: it lets the whole retrieval
pipeline, its tests and its evaluation harness run in CI with no API key, no
model download and no network. A real sentence-transformer backend plugs into
the same protocol when one is available.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

from .bm25 import tokenize


class Embedder(Protocol):
    """Anything that turns text into a fixed-width unit vector."""

    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


def _l2_normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity. Inputs are assumed L2-normalised."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")
    return sum(x * y for x, y in zip(a, b))


class HashingEmbedder:
    """Feature-hashing embedder over token unigrams and bigrams.

    Each token is hashed to a bucket with a signed contribution, weighted by
    ``1/sqrt(len(token))`` so that long compound German nouns do not dominate a
    vector purely by virtue of being long. Bigrams give the representation a
    little word-order sensitivity, which pure bag-of-words hashing lacks.

    This captures lexical overlap, not semantics. It is honest about that: see
    ``docs/evaluation.md`` for the measured gap against a real dense model.
    """

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % self.dim
        sign = 1.0 if (value >> 63) & 1 else -1.0
        return index, sign

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = tokenize(text)
            features = list(tokens)
            features.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
            for feature in features:
                index, sign = self._bucket(feature)
                vec[index] += sign / math.sqrt(len(feature))
            out.append(_l2_normalise(vec))
        return out


class SentenceTransformerEmbedder:
    """Real dense embeddings, used when ``sentence-transformers`` is installed.

    Kept behind a lazy import so that importing this module never drags in
    torch; the pipeline selects a backend at construction time.
    """

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]


def build_embedder(prefer_dense: bool = False, dim: int = 512) -> Embedder:
    """Return the best embedder available, falling back to hashing.

    The fallback is reported by the caller rather than hidden, because which
    backend produced a benchmark number changes how that number should be read.
    """
    if prefer_dense:
        try:
            return SentenceTransformerEmbedder()
        except Exception:  # noqa: BLE001 - any import or download failure falls back
            pass
    return HashingEmbedder(dim=dim)
