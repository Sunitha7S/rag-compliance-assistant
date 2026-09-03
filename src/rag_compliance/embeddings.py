"""Embedding providers behind one protocol, selected by name.

Three backends, all interchangeable:

* ``local``   — sentence-transformers, a real multilingual dense model. The
  production default and what the published benchmark should be run with.
* ``api``     — any OpenAI-compatible ``/v1/embeddings`` endpoint (OpenAI,
  Voyage, Together, a self-hosted TEI server). No provider SDK required.
* ``hashing`` — dependency-free feature hashing. Not semantic. It exists so the
  test suite and CI can run retrieval end to end with no model, no key and no
  network, and as an explicit lexical floor in the ablation.

Selection is by ``EMBEDDING_PROVIDER``. The resolved backend is reported through
:meth:`Embedder.describe` and surfaced in ``/health`` and in every benchmark
report, because *which backend produced a number changes how that number should
be read*. A silent fallback would make a lexical score look like a semantic one,
so the fallback is loud: it warns, and it records itself in ``fallback_reason``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .bm25 import tokenize

logger = logging.getLogger(__name__)

# Default is multilingual on purpose: the corpus is English, the questions are
# bilingual, and cross-lingual retrieval is the case a monolingual model fails.
DEFAULT_LOCAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_API_MODEL = "text-embedding-3-small"


@dataclass(frozen=True)
class EmbedderInfo:
    """What actually produced these vectors."""

    provider: str
    model: str
    dim: int
    semantic: bool
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "model": self.model,
            "dim": self.dim,
            "semantic": self.semantic,
            "fallback_reason": self.fallback_reason,
        }


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into fixed-width unit vectors."""

    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def describe(self) -> EmbedderInfo:
        ...


def l2_normalise(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return list(vec)
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity. Inputs are assumed L2-normalised."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")
    return sum(x * y for x, y in zip(a, b, strict=True))


class HashingEmbedder:
    """Feature hashing over token unigrams and bigrams.

    Captures lexical overlap, not semantics: a paraphrase sharing no vocabulary
    with its answer will not be retrieved. ``semantic=False`` says so
    programmatically so reports cannot misrepresent it.
    """

    def __init__(self, dim: int = 512, fallback_reason: str | None = None) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        # Set when this instance stands in for a backend that failed to load, so
        # the substitution travels with the vectors into every report.
        self.fallback_reason = fallback_reason

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = tokenize(text)
            features = list(tokens)
            # Uneven by construction: n tokens yield n-1 bigrams.
            features.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False))
            for feature in features:
                index, sign = self._bucket(feature)
                # Long compound German nouns would otherwise dominate a vector
                # purely by being long.
                vec[index] += sign / math.sqrt(len(feature))
            out.append(l2_normalise(vec))
        return out

    def describe(self) -> EmbedderInfo:
        return EmbedderInfo(
            "hashing",
            f"blake2b-{self.dim}",
            self.dim,
            semantic=False,
            fallback_reason=self.fallback_reason,
        )


class LocalEmbedder:
    """sentence-transformers running in-process on CPU or GPU."""

    def __init__(
        self, model_name: str = DEFAULT_LOCAL_MODEL, device: str | None = None, batch_size: int = 32
    ) -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=device)
        # Renamed in sentence-transformers 5.x; support both so the pin can move.
        get_dim = getattr(
            self._model, "get_embedding_dimension", None
        ) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [[float(x) for x in row] for row in vectors]

    def describe(self) -> EmbedderInfo:
        return EmbedderInfo("local", self.model_name, self.dim, semantic=True)


class ApiEmbedder:
    """Any OpenAI-compatible ``/v1/embeddings`` endpoint.

    Deliberately spoken to over plain HTTP rather than through a vendor SDK, so
    swapping OpenAI for Voyage, Together or a self-hosted TEI server is a base-URL
    change and nothing else.
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_API_MODEL,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        batch_size: int = 64,
    ) -> None:
        import httpx  # noqa: PLC0415

        if not api_key:
            raise ValueError("api embedder requires an API key")
        self.model = model
        self.batch_size = batch_size
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        # One probe call establishes the dimension rather than hard-coding a
        # per-model table that would rot as providers change models.
        self.dim = len(self._embed_batch(["dimension probe"])[0])

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        response = self._client.post(
            "/embeddings", json={"model": self.model, "input": list(texts)}
        )
        response.raise_for_status()
        payload = response.json()
        # Providers do not guarantee response order; sort by index explicitly.
        rows = sorted(payload["data"], key=lambda d: d["index"])
        return [l2_normalise(row["embedding"]) for row in rows]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return out

    def describe(self) -> EmbedderInfo:
        return EmbedderInfo("api", self.model, self.dim, semantic=True)


class CachingEmbedder:
    """Content-addressed cache in front of any embedder.

    Ingestion and evaluation embed the same passages repeatedly; with a network
    or CPU-model backend that is the dominant cost. Keys are BLAKE2b digests of
    the text, so the cache is correct across processes and safe to persist later.
    Guarded by a lock because FastAPI serves sync endpoints from a threadpool.
    """

    def __init__(self, inner: Embedder, max_entries: int = 50_000) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self.max_entries = max_entries
        self.dim = inner.dim
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        results: list[list[float] | None] = [None] * len(texts)

        with self._lock:
            for i, key in enumerate(keys):
                hit = self._cache.get(key)
                if hit is not None:
                    results[i] = hit

        missing = [i for i, r in enumerate(results) if r is None]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)

        if missing:
            computed = self._inner.embed([texts[i] for i in missing])
            with self._lock:
                for i, vector in zip(missing, computed, strict=True):
                    results[i] = vector
                    if len(self._cache) < self.max_entries:
                        self._cache[keys[i]] = vector

        return [r for r in results if r is not None]

    def describe(self) -> EmbedderInfo:
        return self._inner.describe()

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "entries": len(self._cache)}


def build_embedder(
    provider: str = "hashing",
    *,
    model: str | None = None,
    dim: int = 512,
    api_key: str | None = None,
    api_base_url: str = "https://api.openai.com/v1",
    device: str | None = None,
    cache: bool = True,
    strict: bool = False,
) -> Embedder:
    """Construct the requested embedder.

    ``strict=True`` turns an unavailable backend into an error instead of a
    fallback. Benchmarks run strict: silently publishing a hashing score under a
    "local" label would be the single most misleading thing this codebase could
    do.
    """
    provider = (provider or "hashing").strip().lower()
    if provider not in {"hashing", "local", "api"}:
        raise ValueError(f"unknown embedding provider: {provider!r}")

    inner: Embedder
    fallback_reason: str | None = None

    if provider == "hashing":
        inner = HashingEmbedder(dim=dim)
    else:
        try:
            if provider == "local":
                inner = LocalEmbedder(model or DEFAULT_LOCAL_MODEL, device=device)
            else:
                key = api_key or os.environ.get("EMBEDDING_API_KEY", "")
                inner = ApiEmbedder(key, model or DEFAULT_API_MODEL, base_url=api_base_url)
        except Exception as exc:  # noqa: BLE001 - any backend failure is reportable
            if strict:
                raise RuntimeError(
                    f"embedding provider {provider!r} unavailable and strict=True: {exc}"
                ) from exc
            fallback_reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "embedding provider %r unavailable (%s); falling back to hashing. "
                "Retrieval scores will be lexical, not semantic.",
                provider,
                fallback_reason,
            )
            inner = HashingEmbedder(dim=dim, fallback_reason=fallback_reason)

    return CachingEmbedder(inner) if cache else inner
