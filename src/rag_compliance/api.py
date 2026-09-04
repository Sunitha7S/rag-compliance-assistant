"""FastAPI surface.

Pydantic lives here and only here: it validates the HTTP boundary, while the
retrieval core stays on plain dataclasses so it can run without the dependency.

Two liveness endpoints, deliberately distinct:

* ``/health`` — the process is up. Used by the container healthcheck.
* ``/ready``  — the process is up *and* has a usable index. Used by a load
  balancer, which should not send traffic to an instance that would answer
  every question with an abstention.

``/`` serves a single self-contained page that drives ``/query`` from the
browser. A deployed API whose root returns 404 is indistinguishable from a
broken one to anyone who did not write it, and the page costs no dependency:
it is package data read once at startup, with no build step and no CDN.
"""

from __future__ import annotations

import logging
import time
import uuid
from importlib import resources

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import Settings
from .pipeline import RagPipeline
from .security import (
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    html_csp_for,
)

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_\-. ]+$")
    text: str = Field(min_length=1)
    source_url: str | None = Field(default=None, max_length=2000)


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
    request_id: str


def _demo_page() -> str:
    """Read the demo page out of the package.

    Deliberately not guarded: the file is package data, so a miss means the
    wheel was built wrong. Failing at startup surfaces that in CI, whereas a
    silent fallback would ship a broken root path to production.
    """
    return resources.files("rag_compliance").joinpath("static/index.html").read_text("utf-8")


def create_app(settings: Settings | None = None, pipeline: RagPipeline | None = None) -> FastAPI:
    """Build the app.

    Both dependencies are injectable so tests can drive a pipeline over a fixture
    corpus without touching the environment or the filesystem.
    """
    settings = settings or Settings.from_env()
    settings.raise_if_invalid()

    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    app = FastAPI(
        title="RAG Compliance Assistant",
        description="Grounded, citable question answering over regulatory texts.",
        version="0.2.0",
    )
    app.state.pipeline = pipeline or RagPipeline(settings)
    app.state.settings = settings

    # Read once, not per request: the page never changes for the life of the
    # process, and a 0.1-CPU free instance should not re-read it on every hit.
    # Loaded here rather than beside its route because the CSP is derived from it.
    demo_page = _demo_page()

    # Order matters: size limiting runs before rate limiting so an oversized body
    # is rejected without spending a token from the caller's bucket.
    if settings.rate_limit_enabled:
        app.add_middleware(
            RateLimitMiddleware,
            requests=settings.rate_limit_requests,
            window_s=settings.rate_limit_window_s,
            burst=settings.rate_limit_burst,
            trusted_proxy_hops=settings.trusted_proxy_hops,
        )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)

    origins = settings.cors_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["content-type"],
        )

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        """Attach a request id to every response and log line."""
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response

    # Added last, so it wraps everything above: a 413 from the body limiter and a
    # 429 from the rate limiter must carry the same headers as a 200.
    app.add_middleware(SecurityHeadersMiddleware, html_csp=html_csp_for(demo_page))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        """The browsable demo. Excluded from the schema; it is not an API."""
        return HTMLResponse(demo_page)

    @app.get("/health")
    def health() -> dict[str, object]:
        """Liveness plus the effective configuration, secrets redacted."""
        return {
            "status": "ok",
            "version": app.version,
            "stats": app.state.pipeline.stats(),
            "settings": settings.public_dict(),
        }

    @app.get("/ready")
    def ready() -> dict[str, object]:
        """Readiness: refuse traffic when the index is empty."""
        indexed = len(app.state.pipeline.retriever)
        if indexed == 0:
            raise HTTPException(status_code=503, detail="index is empty")
        return {"status": "ready", "chunks_indexed": indexed}

    @app.post("/ingest")
    def ingest(request: IngestRequest, http_request: Request) -> dict[str, object]:
        try:
            indexed = app.state.pipeline.ingest_text(
                request.doc_id, request.text, source_url=request.source_url
            )
        except ValueError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc

        if indexed == 0:
            raise HTTPException(status_code=422, detail="document produced no chunks")
        logger.info(
            "ingest doc_id=%s chunks=%d request_id=%s",
            request.doc_id,
            indexed,
            getattr(http_request.state, "request_id", "-"),
        )
        return {"doc_id": request.doc_id, "chunks_indexed": indexed}

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, object]:
        removed = app.state.pipeline.delete_document(doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"unknown document: {doc_id}")
        return {"doc_id": doc_id, "chunks_removed": removed}

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest, http_request: Request) -> QueryResponse:
        request_id = getattr(http_request.state, "request_id", "-")
        started = time.perf_counter()
        answer = app.state.pipeline.query(request.question, top_k=request.top_k)
        latency_ms = (time.perf_counter() - started) * 1000.0

        logger.info(
            "query abstained=%s citations=%d latency_ms=%.1f request_id=%s",
            answer.abstained,
            len(answer.citations),
            latency_ms,
            request_id,
        )
        return QueryResponse(
            question=answer.question,
            answer=answer.text,
            abstained=answer.abstained,
            generator=answer.generator,
            citations=[CitationModel(**c.to_dict()) for c in answer.citations],
            latency_ms=round(latency_ms, 2),
            request_id=request_id,
        )

    return app
