"""Configuration, resolved once from the environment.

Everything that varies between a laptop, CI and a deployment lives here. No
module reads ``os.environ`` directly, so the effective configuration of a run is
always inspectable in one place — and printable, which is what
``/health`` exposes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any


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


@dataclass(frozen=True)
class Settings:
    """Effective runtime settings."""

    corpus_dir: str = "data/corpus"
    embedding_dim: int = 512
    prefer_dense: bool = False
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    chunk_max_words: int = 220
    chunk_overlap_words: int = 40
    qdrant_url: str | None = None
    qdrant_collection: str = "compliance"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            corpus_dir=os.environ.get("CORPUS_DIR", cls.corpus_dir),
            embedding_dim=_env_int("EMBEDDING_DIM", cls.embedding_dim),
            prefer_dense=_env_bool("PREFER_DENSE", cls.prefer_dense),
            top_k=_env_int("TOP_K", cls.top_k),
            candidate_k=_env_int("CANDIDATE_K", cls.candidate_k),
            rrf_k=_env_int("RRF_K", cls.rrf_k),
            chunk_max_words=_env_int("CHUNK_MAX_WORDS", cls.chunk_max_words),
            chunk_overlap_words=_env_int("CHUNK_OVERLAP_WORDS", cls.chunk_overlap_words),
            qdrant_url=os.environ.get("QDRANT_URL") or None,
            qdrant_collection=os.environ.get("QDRANT_COLLECTION", cls.qdrant_collection),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
            anthropic_model=os.environ.get("ANTHROPIC_MODEL", cls.anthropic_model),
            log_level=os.environ.get("LOG_LEVEL", cls.log_level).upper(),
        )

    def public_dict(self) -> dict[str, Any]:
        """Settings with secrets redacted, safe to serve from an endpoint."""
        data = asdict(self)
        data["anthropic_api_key"] = "set" if self.anthropic_api_key else None
        return data
