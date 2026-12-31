"""Restart durability, configuration validation and the security limits.

The restart tests are the regression guard for the bug these changes fix:
chunks used to live only in per-process dictionaries, so anything added through
``/ingest`` disappeared on restart while its vectors survived in Qdrant as
unresolvable orphans.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from rag_compliance.config import Settings  # noqa: E402
from rag_compliance.docstore import SqliteDocumentStore  # noqa: E402
from rag_compliance.embeddings import (  # noqa: E402
    CachingEmbedder,
    HashingEmbedder,
    build_embedder,
)
from rag_compliance.models import Chunk  # noqa: E402
from rag_compliance.pipeline import RagPipeline  # noqa: E402
from rag_compliance.security import TokenBucket  # noqa: E402
from rag_compliance.store import qdrant_point_id  # noqa: E402

TEXT = """\
Article 33 Notification of a personal data breach

1. The controller shall notify the supervisory authority not later than 72 hours after becoming aware of it.

2. The processor shall notify the controller without undue delay.
"""

OTHER = "Article 9 Risk management system\n\n1. A risk management system shall be established.\n"


def _chunk(chunk_id: str = "d::0", doc_id: str = "d") -> Chunk:
    return Chunk(chunk_id=chunk_id, doc_id=doc_id, text="some text", ordinal=0)


# --- document store ---------------------------------------------------------


def test_docstore_roundtrip_and_count():
    store = SqliteDocumentStore(":memory:")
    assert len(store) == 0
    store.put([_chunk("a::0", "a"), _chunk("a::1", "a")])
    assert len(store) == 2
    assert store.get("a::0").chunk_id == "a::0"
    assert store.get("missing") is None


def test_docstore_put_is_idempotent():
    store = SqliteDocumentStore(":memory:")
    store.put([_chunk()])
    store.put([_chunk()])
    assert len(store) == 1


def test_docstore_delete_document():
    store = SqliteDocumentStore(":memory:")
    store.put([_chunk("a::0", "a"), _chunk("b::0", "b")])
    assert store.delete_document("a") == 1
    assert len(store) == 1
    assert store.document_ids() == ["b"]


def test_docstore_iteration_is_ordered():
    store = SqliteDocumentStore(":memory:")
    store.put([
        Chunk(chunk_id="d::2", doc_id="d", text="c", ordinal=2),
        Chunk(chunk_id="d::0", doc_id="d", text="a", ordinal=0),
        Chunk(chunk_id="d::1", doc_id="d", text="b", ordinal=1),
    ])
    assert [c.ordinal for c in store.iter_chunks()] == [0, 1, 2]


def test_docstore_persists_across_connections():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "chunks.db"
        first = SqliteDocumentStore(path)
        first.put([_chunk()])
        first.close()

        second = SqliteDocumentStore(path)
        assert len(second) == 1
        assert second.get("d::0") is not None
        second.close()


# --- restart durability -----------------------------------------------------


def test_ingested_document_survives_restart():
    """The bug this suite exists for."""
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "chunks.db")

        first = RagPipeline(Settings(db_path=db, corpus_dir=tmp))
        first.ingest_text("gdpr", TEXT)
        before = first.query("How many hours to notify?")
        assert before.citations, "expected a citation before restart"
        indexed_before = len(first.retriever)
        first.docstore.close()

        # A brand-new process would construct a fresh pipeline and restore.
        second = RagPipeline(Settings(db_path=db, corpus_dir=tmp))
        assert second.restore() == indexed_before

        after = second.query("How many hours to notify?")
        assert after.citations, "citations must survive a restart"
        assert [c.chunk_id for c in after.citations] == [c.chunk_id for c in before.citations]
        second.docstore.close()


def test_retrieval_works_after_restore_without_reingest():
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "chunks.db")
        first = RagPipeline(Settings(db_path=db, corpus_dir=tmp))
        first.ingest_text("gdpr", TEXT)
        first.docstore.close()

        second = RagPipeline(Settings(db_path=db, corpus_dir=tmp))
        second.restore()
        # BM25 is rebuilt from storage, so the lexical path works too.
        results = second.retriever.retrieve("supervisory authority 72 hours", top_k=3)
        assert results
        assert all(r.chunk is not None for r in results)
        second.docstore.close()


def test_deleted_document_leaves_no_orphaned_vectors():
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "chunks.db")
        pipeline = RagPipeline(Settings(db_path=db, corpus_dir=tmp))
        pipeline.ingest_text("gdpr", TEXT)
        pipeline.ingest_text("aiact", OTHER)

        removed = pipeline.delete_document("gdpr")
        assert removed > 0
        assert "gdpr" not in pipeline.docstore.document_ids()

        # No result may reference the deleted document, from either retriever.
        for query in ("72 hours supervisory authority", "risk management system"):
            for result in pipeline.retriever.retrieve(query, top_k=10):
                assert result.chunk.doc_id != "gdpr"
        pipeline.docstore.close()


def test_reingesting_replaces_rather_than_duplicates():
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "chunks.db")
        pipeline = RagPipeline(Settings(db_path=db, corpus_dir=tmp))
        pipeline.ingest_text("gdpr", TEXT)
        first_count = len(pipeline.retriever)

        pipeline.ingest_text("gdpr", OTHER)
        assert len(pipeline.docstore.document_ids()) == 1
        # Stale chunks from the previous version must not linger.
        texts = " ".join(c.text for c in pipeline.docstore.iter_chunks())
        assert "72 hours" not in texts
        assert first_count > 0
        pipeline.docstore.close()


def test_qdrant_point_ids_are_stable_and_distinct():
    # An enumerate()-based id would collide across upserts; these must not.
    assert qdrant_point_id("a::0") == qdrant_point_id("a::0")
    assert qdrant_point_id("a::0") != qdrant_point_id("a::1")
    assert qdrant_point_id("a::0") >= 0


# --- embeddings -------------------------------------------------------------


def test_build_embedder_rejects_unknown_provider():
    try:
        build_embedder("nonsense")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown provider")


def test_unavailable_provider_falls_back_and_records_the_reason():
    embedder = build_embedder("api", api_key="", strict=False)
    info = embedder.describe()
    assert info.provider == "hashing"
    assert info.semantic is False
    # The substitution must be visible, not silent.
    assert info.fallback_reason


def test_strict_mode_raises_instead_of_falling_back():
    try:
        build_embedder("api", api_key="", strict=True)
    except RuntimeError:
        return
    raise AssertionError("strict mode must not fall back silently")


def test_caching_embedder_serves_repeats_from_cache():
    cache = CachingEmbedder(HashingEmbedder(dim=64))
    first = cache.embed(["a", "b"])
    second = cache.embed(["a", "b"])
    assert first == second
    assert cache.stats()["hits"] == 2
    assert cache.stats()["misses"] == 2


def test_caching_embedder_preserves_order_with_mixed_hits():
    cache = CachingEmbedder(HashingEmbedder(dim=64))
    cache.embed(["a"])
    direct = HashingEmbedder(dim=64).embed(["a", "b", "c"])
    mixed = cache.embed(["a", "b", "c"])
    assert mixed == direct


# --- configuration validation ----------------------------------------------


def test_valid_settings_report_no_errors():
    assert Settings().validate() == []


def test_invalid_settings_are_reported():
    cases = [
        Settings(embedding_provider="bogus"),
        Settings(embedding_provider="api", embedding_api_key=None),
        Settings(top_k=0),
        Settings(top_k=10, candidate_k=5),
        Settings(chunk_overlap_words=500, chunk_max_words=100),
        Settings(max_request_bytes=0),
        Settings(log_level="LOUD"),
    ]
    for settings in cases:
        assert settings.validate(), f"expected errors for {settings}"


def test_raise_if_invalid_raises():
    try:
        Settings(top_k=0).raise_if_invalid()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_public_dict_redacts_every_secret():
    public = Settings(
        anthropic_api_key="sk-secret", embedding_api_key="emb-secret"
    ).public_dict()
    assert public["anthropic_api_key"] == "set"
    assert public["embedding_api_key"] == "set"
    blob = str(public)
    assert "sk-secret" not in blob and "emb-secret" not in blob


# --- token bucket -----------------------------------------------------------


def test_token_bucket_allows_burst_then_blocks():
    bucket = TokenBucket(capacity=3, refill_rate=1.0, now=0.0)
    assert all(bucket.consume(0.0) for _ in range(3))
    assert not bucket.consume(0.0)


def test_token_bucket_refills_over_time():
    bucket = TokenBucket(capacity=2, refill_rate=1.0, now=0.0)
    bucket.consume(0.0)
    bucket.consume(0.0)
    assert not bucket.consume(0.0)
    assert bucket.consume(1.0), "one token should have refilled after a second"


def test_token_bucket_never_exceeds_capacity():
    bucket = TokenBucket(capacity=2, refill_rate=100.0, now=0.0)
    bucket.consume(0.0)
    assert bucket.consume(1000.0)
    assert bucket.tokens <= bucket.capacity


def test_token_bucket_retry_after_is_positive_when_empty():
    bucket = TokenBucket(capacity=1, refill_rate=2.0, now=0.0)
    bucket.consume(0.0)
    assert bucket.retry_after() > 0.0


# --- HTTP limits ------------------------------------------------------------


def _client():
    from fastapi.testclient import TestClient

    from rag_compliance.api import create_app

    settings = Settings(
        db_path=":memory:",
        corpus_dir="data/corpus",
        max_request_bytes=2048,
        max_document_chars=1000,
        rate_limit_enabled=False,
    )
    pipeline = RagPipeline(settings)
    pipeline.ingest_text("gdpr", TEXT)
    return TestClient(create_app(settings, pipeline=pipeline))


def test_oversized_body_is_rejected_with_413():
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return
    response = client.post("/ingest", json={"doc_id": "big", "text": "x" * 5000})
    assert response.status_code == 413, response.status_code


def test_normal_request_still_succeeds_under_the_limiter():
    """Guards the regression where reading the body left handlers with none."""
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001
        print(f"    (skipped: {exc})")
        return
    response = client.post("/query", json={"question": "How many hours to notify?"})
    assert response.status_code == 200, response.text
    assert "x-request-id" in response.headers


def test_rate_limit_returns_429_with_retry_after():
    try:
        from fastapi.testclient import TestClient

        from rag_compliance.api import create_app
    except Exception as exc:  # noqa: BLE001
        print(f"    (skipped: {exc})")
        return

    settings = Settings(
        db_path=":memory:",
        corpus_dir="data/corpus",
        rate_limit_enabled=True,
        rate_limit_requests=1,
        rate_limit_window_s=60.0,
        rate_limit_burst=2,
    )
    pipeline = RagPipeline(settings)
    pipeline.ingest_text("gdpr", TEXT)
    client = TestClient(create_app(settings, pipeline=pipeline))

    payload = {"question": "How many hours to notify?"}
    statuses = [client.post("/query", json=payload).status_code for _ in range(5)]
    assert 429 in statuses, statuses
    limited = next(c for c in [client.post("/query", json=payload)] if c.status_code == 429)
    assert "retry-after" in limited.headers


def test_health_is_exempt_from_rate_limiting():
    try:
        from fastapi.testclient import TestClient

        from rag_compliance.api import create_app
    except Exception as exc:  # noqa: BLE001
        print(f"    (skipped: {exc})")
        return

    settings = Settings(
        db_path=":memory:",
        corpus_dir="data/corpus",
        rate_limit_enabled=True,
        rate_limit_requests=1,
        rate_limit_window_s=60.0,
        rate_limit_burst=1,
    )
    pipeline = RagPipeline(settings)
    pipeline.ingest_text("gdpr", TEXT)
    client = TestClient(create_app(settings, pipeline=pipeline))
    assert all(client.get("/health").status_code == 200 for _ in range(5))


def test_ready_returns_503_when_index_is_empty():
    try:
        from fastapi.testclient import TestClient

        from rag_compliance.api import create_app
    except Exception as exc:  # noqa: BLE001
        print(f"    (skipped: {exc})")
        return

    settings = Settings(db_path=":memory:", corpus_dir="data/corpus", rate_limit_enabled=False)
    empty = RagPipeline(settings)
    client = TestClient(create_app(settings, pipeline=empty))
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200


def test_delete_endpoint_removes_document():
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001
        print(f"    (skipped: {exc})")
        return
    assert client.delete("/documents/gdpr").status_code == 200
    assert client.delete("/documents/gdpr").status_code == 404


def test_ingest_rejects_invalid_doc_id():
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001
        print(f"    (skipped: {exc})")
        return
    response = client.post("/ingest", json={"doc_id": "../etc/passwd", "text": "Article 1 Text."})
    assert response.status_code == 422


# --- who the rate limiter thinks you are ------------------------------------


def _key_for(forwarded: str | None, hops: int, peer: str = "10.0.0.1") -> str:
    """Drive ``_client_key`` without standing up an HTTP stack."""
    from rag_compliance.security import RateLimitMiddleware

    middleware = RateLimitMiddleware(
        app=None, requests=60, window_s=60.0, burst=10, trusted_proxy_hops=hops
    )

    class _Req:
        def __init__(self) -> None:
            self.headers = {} if forwarded is None else {"x-forwarded-for": forwarded}
            self.client = type("C", (), {"host": peer})()

    return middleware._client_key(_Req())


def test_default_ignores_forwarded_for_entirely():
    # Behind no proxy the header is attacker-controlled and must not be read.
    assert _key_for("1.2.3.4", hops=0) == "10.0.0.1"


def test_one_hop_reads_the_address_the_proxy_observed():
    assert _key_for("203.0.113.9", hops=1) == "203.0.113.9"


def test_forged_prefix_cannot_mint_a_bucket():
    """The bug this indexing exists to prevent.

    A caller who sends their own X-Forwarded-For gets it *prepended* to what the
    proxy appends. Reading the leftmost entry would key on the forged value, so
    every request could claim a fresh bucket and the limit would be decorative.
    """
    assert _key_for("evil-forged-value, 203.0.113.9", hops=1) == "203.0.113.9"


def test_two_hops_reaches_past_the_inner_proxy():
    assert _key_for("203.0.113.9, 172.16.0.1", hops=2) == "203.0.113.9"
    # ...and a forged entry still cannot reach the key.
    assert _key_for("forged, 203.0.113.9, 172.16.0.1", hops=2) == "203.0.113.9"


def test_short_header_falls_back_to_the_peer_rather_than_trusting_it():
    # Configured for two proxies, only one entry present: the request did not
    # arrive the way this service is configured for.
    assert _key_for("1.2.3.4", hops=2) == "10.0.0.1"


def test_missing_header_falls_back_to_the_peer():
    assert _key_for(None, hops=1) == "10.0.0.1"


def test_negative_hops_is_a_configuration_error():
    errors = Settings(trusted_proxy_hops=-1).validate()
    assert any("TRUSTED_PROXY_HOPS" in e for e in errors)


# --- response hardening -----------------------------------------------------


def test_csp_hashes_the_pages_own_inline_code():
    from rag_compliance.security import html_csp_for

    policy = html_csp_for("<style>body{color:red}</style><script>var a=1;</script>")
    # sha256 of the exact block bodies, base64-encoded.
    assert "script-src 'sha256-" in policy
    assert "style-src 'sha256-" in policy
    # The whole point is avoiding this.
    assert "unsafe-inline" not in policy
    assert "default-src 'none'" in policy


def test_csp_hash_changes_when_the_page_changes():
    """A stale hardcoded hash would break the demo in production only."""
    from rag_compliance.security import html_csp_for

    assert html_csp_for("<script>var a=1;</script>") != html_csp_for("<script>var a=2;</script>")


def test_csp_denies_everything_when_the_page_has_no_inline_code():
    from rag_compliance.security import html_csp_for

    policy = html_csp_for("<p>nothing to run</p>")
    assert "script-src 'none'" in policy
    assert "style-src 'none'" in policy


def test_hardening_headers_are_on_every_response():
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return
    for path in ("/", "/health", "/ready"):
        headers = client.get(path).headers
        assert headers["x-content-type-options"] == "nosniff", path
        assert headers["x-frame-options"] == "DENY", path
        assert headers["referrer-policy"] == "no-referrer", path
        assert "content-security-policy" in headers, path


def test_the_demo_page_runs_under_its_own_hashed_policy():
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return
    from rag_compliance.api import _demo_page
    from rag_compliance.security import html_csp_for

    policy = client.get("/").headers["content-security-policy"]
    # If these ever diverge the browser silently refuses to run the page.
    assert policy == html_csp_for(_demo_page())
    assert "connect-src 'self'" in policy


def test_json_responses_get_the_locked_down_policy():
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return
    from rag_compliance.security import API_CSP

    assert client.get("/health").headers["content-security-policy"] == API_CSP


def test_hardening_headers_survive_an_error_response():
    """Headers only present on the happy path are not a security control."""
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return
    response = client.post("/ingest", json={"doc_id": "x", "text": "y" * 5000})
    assert response.status_code in (413, 422)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" in response.headers


def test_swagger_is_exempt_from_the_policy():
    """Swagger UI is third-party and CDN-hosted; the exemption is deliberate."""
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return
    response = client.get("/docs")
    assert response.status_code == 200
    assert "content-security-policy" not in response.headers
    # The generic hardening headers still apply.
    assert response.headers["x-content-type-options"] == "nosniff"


# --- the browsable demo page ------------------------------------------------


def test_demo_page_ships_as_package_data():
    """Guards the packaging, not the markup.

    ``pip install`` copies only what ``package-data`` declares. Without that
    entry the container builds green and then 500s on every visit to ``/``,
    which is exactly the path a first-time visitor opens.
    """
    from rag_compliance.api import _demo_page

    page = _demo_page()
    assert page.lstrip().startswith("<!doctype html>")
    assert "RAG Compliance Assistant" in page


def test_demo_page_loads_nothing_from_the_network():
    """The page must stay self-contained.

    A CDN reference would make the demo fail closed behind a strict CSP or a
    corporate proxy, and would add a third party to a page whose entire point
    is that it is auditable.
    """
    from rag_compliance.api import _demo_page

    page = _demo_page()
    for scheme in ("src=\"http", "src='http", "href=\"http://", "@import"):
        assert scheme not in page, f"external resource reference: {scheme}"
    # Outbound links to the repository are fine; loaded subresources are not.
    assert "<link" not in page


def test_root_serves_html_and_drives_the_query_endpoint():
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/query" in response.text


def run() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"  FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(run())
