"""FastAPI surface.

Pydantic lives here and only here: it validates the HTTP boundary, while the
retrieval core stays on plain dataclasses so it can run without the dependency.
"""

from __future__ import annotations

import logging
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .pipeline import RagPipeline

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    source_url: str | None = None


class CitationModel(BaseModel):
    chunk_id: str
    label: str
    quote: str
    source_url: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    generator: str
    citations: list[CitationModel]
    latency_ms: float


def create_app(settings: Settings | None = None, pipeline: RagPipeline | None = None) -> FastAPI:
    """Build the app.

    Both dependencies are injectable so tests can drive a pipeline over a fixture
    corpus without touching the environment or the filesystem.
    """
    settings = settings or Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    app = FastAPI(
        title="RAG Compliance Assistant",
        description="Grounded, citable question answering over regulatory texts.",
        version="0.1.0",
    )
    app.state.pipeline = pipeline or RagPipeline(settings)

    @app.get("/health")
    def health() -> dict[str, object]:
        """Liveness plus the effective configuration, secrets redacted."""
        return {
            "status": "ok",
            "stats": app.state.pipeline.stats(),
            "settings": settings.public_dict(),
        }

    @app.post("/ingest")
    def ingest(request: IngestRequest) -> dict[str, object]:
        indexed = app.state.pipeline.ingest_text(
            request.doc_id, request.text, source_url=request.source_url
        )
        if indexed == 0:
            raise HTTPException(status_code=422, detail="document produced no chunks")
        return {"doc_id": request.doc_id, "chunks_indexed": indexed}

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        started = time.perf_counter()
        answer = app.state.pipeline.query(request.question, top_k=request.top_k)
        latency_ms = (time.perf_counter() - started) * 1000.0

        logger.info(
            "query abstained=%s citations=%d latency_ms=%.1f",
            answer.abstained,
            len(answer.citations),
            latency_ms,
        )
        return QueryResponse(
            question=answer.question,
            answer=answer.text,
            abstained=answer.abstained,
            generator=answer.generator,
            citations=[CitationModel(**c.to_dict()) for c in answer.citations],
            latency_ms=round(latency_ms, 2),
        )

    return app
