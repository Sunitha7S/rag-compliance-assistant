"""ASGI entry point.

Separate from :mod:`rag_compliance.api` so importing the app factory in tests
never triggers ingestion, while the deployed container restores durable state and
ingests the corpus at startup — and is therefore able to answer the moment it
reports ready.

Startup order matters:

1. validate configuration and fail loudly if it is wrong
2. restore previously persisted chunks from the document store
3. ingest the corpus directory only when the store came back empty

Step 3 is conditional so a restart does not re-embed the whole corpus on every
boot; with a real embedding model that is the difference between a container
that starts in a second and one that starts in a minute.
"""

from __future__ import annotations

import logging
import sys

from .api import create_app
from .config import Settings
from .pipeline import RagPipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger(__name__)

settings = Settings.from_env()

errors = settings.validate()
if errors:
    for error in errors:
        logger.error("configuration error: %s", error)
    # Exit rather than serve: a misconfigured instance that answers is worse
    # than one that never starts.
    sys.exit(1)

pipeline = RagPipeline(settings)

restored = pipeline.restore()
logger.info("restored %d chunks from durable storage", restored)

if restored == 0 and settings.reingest_on_startup:
    try:
        result = pipeline.ingest_directory()
        logger.info(
            "startup ingest documents=%d chunks=%d in %.2fs",
            result.documents,
            result.chunks,
            result.elapsed_s,
        )
    except FileNotFoundError:
        # An empty corpus is valid: documents can still arrive over /ingest.
        # Failing startup here would make the container crash-loop.
        logger.warning("corpus directory %s not found; starting empty", settings.corpus_dir)

if pipeline.embedder_info.fallback_reason:
    logger.warning(
        "SERVING WITH A NON-SEMANTIC EMBEDDER (%s). Set EMBEDDING_STRICT=true to "
        "make this fatal instead.",
        pipeline.embedder_info.fallback_reason,
    )

app = create_app(settings, pipeline=pipeline)
