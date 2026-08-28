"""ASGI entry point.

Separate from :mod:`rag_compliance.api` so that importing the app factory in
tests never triggers corpus ingestion, while the deployed container does ingest
at startup and is therefore able to answer the moment it reports healthy.
"""

from __future__ import annotations

import logging

from .api import create_app
from .config import Settings
from .pipeline import RagPipeline

logger = logging.getLogger(__name__)

settings = Settings.from_env()
pipeline = RagPipeline(settings)

try:
    result = pipeline.ingest_directory()
    logger.info(
        "startup ingest documents=%d chunks=%d in %.2fs",
        result.documents,
        result.chunks,
        result.elapsed_s,
    )
except FileNotFoundError:
    # An empty corpus is a valid state: documents can still be added over
    # /ingest. Failing startup here would make the container crash-loop.
    logger.warning("corpus directory %s not found; starting empty", settings.corpus_dir)

app = create_app(settings, pipeline=pipeline)
