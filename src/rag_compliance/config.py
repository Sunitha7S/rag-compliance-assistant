"""Configuration, resolved once from the environment.

No module reads ``os.environ`` directly, so the effective configuration of a run
is inspectable in one place — and printable, which is what ``/health`` exposes.

:meth:`Settings.validate` is run at startup rather than on first request, so a
misconfigured deployment fails immediately and visibly instead of serving wrong
answers quietly.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

VALID_PROVIDERS = {"hashing", "local", "api"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Effective runtime settings."""

    # corpus & storage
    corpus_dir: str = "data/corpus"
    db_path: str = "data/chunks.db"
    reingest_on_startup: bool = True

    # chunking
    chunk_max_words: int = 220
    chunk_overlap_words: int = 40

    # retrieval
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60

    # embeddings
    embedding_provider: str = "hashing"
    embedding_model: str | None = None
    embedding_dim: int = 512
    embedding_api_key: str | None = None
    embedding_api_base_url: str = "https://api.openai.com/v1"
    embedding_device: str | None = None
    embedding_cache: bool = True
    embedding_strict: bool = False

    # vector store
    qdrant_url: str | None = None
    qdrant_collection: str = "compliance"

    # generation
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-6"

    # security limits
    max_request_bytes: int = 1_048_576  # 1 MiB
    max_document_chars: int = 500_000
    max_question_chars: int = 2_000
    rate_limit_requests: int = 60
    rate_limit_window_s: float = 60.0
    rate_limit_burst: int = 10
    rate_limit_enabled: bool = True
    # How many proxies stand in front of this service. 0 keys the rate limiter on
    # the peer address, which behind a load balancer is the balancer itself, so
    # the limit protects the instance but is not per-client. Raising it reads
    # X-Forwarded-For from the right; setting it higher than the real chain reads
    # attacker-supplied entries, so it must be measured, not guessed.
    trusted_proxy_hops: int = 0
    cors_allow_origins: str = ""

    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            corpus_dir=os.environ.get("CORPUS_DIR", cls.corpus_dir),
            db_path=os.environ.get("DB_PATH", cls.db_path),
            reingest_on_startup=_env_bool("REINGEST_ON_STARTUP", cls.reingest_on_startup),
            chunk_max_words=_env_int("CHUNK_MAX_WORDS", cls.chunk_max_words),
            chunk_overlap_words=_env_int("CHUNK_OVERLAP_WORDS", cls.chunk_overlap_words),
            top_k=_env_int("TOP_K", cls.top_k),
            candidate_k=_env_int("CANDIDATE_K", cls.candidate_k),
            rrf_k=_env_int("RRF_K", cls.rrf_k),
            embedding_provider=os.environ.get(
                "EMBEDDING_PROVIDER", cls.embedding_provider
            ).strip().lower(),
            embedding_model=os.environ.get("EMBEDDING_MODEL") or None,
            embedding_dim=_env_int("EMBEDDING_DIM", cls.embedding_dim),
            embedding_api_key=os.environ.get("EMBEDDING_API_KEY") or None,
            embedding_api_base_url=os.environ.get(
                "EMBEDDING_API_BASE_URL", cls.embedding_api_base_url
            ),
            embedding_device=os.environ.get("EMBEDDING_DEVICE") or None,
            embedding_cache=_env_bool("EMBEDDING_CACHE", cls.embedding_cache),
            embedding_strict=_env_bool("EMBEDDING_STRICT", cls.embedding_strict),
            qdrant_url=os.environ.get("QDRANT_URL") or None,
            qdrant_collection=os.environ.get("QDRANT_COLLECTION", cls.qdrant_collection),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
            anthropic_model=os.environ.get("ANTHROPIC_MODEL", cls.anthropic_model),
            max_request_bytes=_env_int("MAX_REQUEST_BYTES", cls.max_request_bytes),
            max_document_chars=_env_int("MAX_DOCUMENT_CHARS", cls.max_document_chars),
            max_question_chars=_env_int("MAX_QUESTION_CHARS", cls.max_question_chars),
            rate_limit_requests=_env_int("RATE_LIMIT_REQUESTS", cls.rate_limit_requests),
            rate_limit_window_s=_env_float("RATE_LIMIT_WINDOW_S", cls.rate_limit_window_s),
            rate_limit_burst=_env_int("RATE_LIMIT_BURST", cls.rate_limit_burst),
            rate_limit_enabled=_env_bool("RATE_LIMIT_ENABLED", cls.rate_limit_enabled),
            trusted_proxy_hops=_env_int("TRUSTED_PROXY_HOPS", cls.trusted_proxy_hops),
            cors_allow_origins=os.environ.get("CORS_ALLOW_ORIGINS", cls.cors_allow_origins),
            log_level=os.environ.get("LOG_LEVEL", cls.log_level).upper(),
        )

    def validate(self) -> list[str]:
        """Return a list of configuration errors. Empty means valid."""
        errors: list[str] = []

        if self.embedding_provider not in VALID_PROVIDERS:
            errors.append(
                f"EMBEDDING_PROVIDER must be one of {sorted(VALID_PROVIDERS)}, "
                f"got {self.embedding_provider!r}"
            )
        if self.embedding_provider == "api" and not self.embedding_api_key:
            errors.append("EMBEDDING_PROVIDER=api requires EMBEDDING_API_KEY")

        if self.top_k <= 0:
            errors.append("TOP_K must be positive")
        if self.candidate_k < self.top_k:
            errors.append("CANDIDATE_K must be >= TOP_K")
        if self.rrf_k <= 0:
            errors.append("RRF_K must be positive")
        if self.chunk_max_words <= 0:
            errors.append("CHUNK_MAX_WORDS must be positive")
        if self.chunk_overlap_words < 0:
            errors.append("CHUNK_OVERLAP_WORDS must not be negative")
        if self.chunk_overlap_words >= self.chunk_max_words:
            errors.append("CHUNK_OVERLAP_WORDS must be < CHUNK_MAX_WORDS")

        if self.max_request_bytes <= 0:
            errors.append("MAX_REQUEST_BYTES must be positive")
        if self.max_question_chars <= 0:
            errors.append("MAX_QUESTION_CHARS must be positive")
        if self.rate_limit_enabled:
            if self.rate_limit_requests <= 0:
                errors.append("RATE_LIMIT_REQUESTS must be positive")
            if self.rate_limit_window_s <= 0:
                errors.append("RATE_LIMIT_WINDOW_S must be positive")
        if self.trusted_proxy_hops < 0:
            errors.append("TRUSTED_PROXY_HOPS must not be negative")

        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            errors.append(f"LOG_LEVEL invalid: {self.log_level!r}")

        return errors

    def raise_if_invalid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("invalid configuration:\n  - " + "\n  - ".join(errors))

    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    def public_dict(self) -> dict[str, Any]:
        """Settings with secrets redacted, safe to serve from an endpoint."""
        data = asdict(self)
        for secret in ("anthropic_api_key", "embedding_api_key"):
            data[secret] = "set" if data[secret] else None
        return data
