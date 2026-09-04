"""Grounding rules, abstention, metrics and the HTTP surface."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.metrics import (  # noqa: E402
    bootstrap_ci,
    citation_grounding,
    evaluate_retrieval,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_compliance.chunking import chunk_document  # noqa: E402
from rag_compliance.config import Settings  # noqa: E402
from rag_compliance.generation import (  # noqa: E402
    ABSTAIN_TEXT,
    ExtractiveAnswerer,
    build_context_block,
    parse_citation_indices,
    renumber_citations,
)
from rag_compliance.models import Chunk, ScoredChunk  # noqa: E402
from rag_compliance.pipeline import RagPipeline  # noqa: E402

TEXT = """\
Article 33 Notification of a personal data breach

1. The controller shall notify the personal data breach to the supervisory authority not later than 72 hours after having become aware of it.
"""


def _contexts() -> list[ScoredChunk]:
    chunks = chunk_document("gdpr", TEXT)
    return [ScoredChunk(chunk=c, score=1.0 / (i + 1)) for i, c in enumerate(chunks)]


# --- citation parsing -------------------------------------------------------


def test_parse_citation_indices_extracts_in_order():
    assert parse_citation_indices("Facts [2] and more [1].", 3) == [2, 1]


def test_parse_citation_indices_drops_out_of_range():
    # [7] is hallucinated when only 3 passages were supplied.
    assert parse_citation_indices("See [7] and [2].", 3) == [2]


def test_parse_citation_indices_deduplicates():
    assert parse_citation_indices("[1] then [1] again", 2) == [1]


def test_parse_citation_indices_rejects_zero():
    assert parse_citation_indices("[0] is not valid", 3) == []


def test_renumber_maps_markers_onto_the_returned_citations():
    # Retrieval positions 3 and 5 become citations 1 and 2, because those are
    # the only two the caller is handed.
    text, indices = renumber_citations("Alpha [3] beta [5].", 5)
    assert text == "Alpha [1] beta [2]."
    assert indices == [3, 5]


def test_renumber_reuses_one_number_for_a_repeated_source():
    text, indices = renumber_citations("Alpha [2] beta [4] gamma [2].", 4)
    assert text == "Alpha [1] beta [2] gamma [1]."
    assert indices == [2, 4]


def test_renumber_removes_hallucinated_markers_from_the_prose():
    # Dropping [7] from the citation list but leaving it in the text would show
    # the reader a marker that resolves to nothing.
    text, indices = renumber_citations("Supported [2] and invented [7].", 3)
    assert text == "Supported [1] and invented."
    assert indices == [2]


def test_extractive_markers_are_exactly_one_to_len_citations():
    answer = ExtractiveAnswerer().answer("How many hours to notify a breach?", _contexts())
    markers = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer.text)})
    assert markers == list(range(1, len(answer.citations) + 1))


def test_context_block_is_numbered_from_one():
    block = build_context_block(_contexts())
    assert block.startswith("[1] (")


# --- extractive answerer ----------------------------------------------------


def test_extractive_answer_cites_and_grounds():
    answer = ExtractiveAnswerer().answer("How many hours to notify a breach?", _contexts())
    assert not answer.abstained
    assert answer.citations
    retrieved_ids = {s.chunk.chunk_id for s in answer.retrieved}
    assert all(c.chunk_id in retrieved_ids for c in answer.citations)


def test_extractive_abstains_without_context():
    answer = ExtractiveAnswerer().answer("anything at all", [])
    assert answer.abstained
    assert answer.text == ABSTAIN_TEXT
    assert answer.citations == []


def test_extractive_abstains_when_nothing_overlaps():
    answer = ExtractiveAnswerer(min_overlap=2).answer("zzzz qqqq", _contexts())
    assert answer.abstained


def test_extractive_prefers_substance_over_headings():
    """Regression: short headings used to outrank the answering paragraph.

    'Notification of a personal data breach...' is an article heading — short and
    dense in query terms, so length normalisation ranked it first. The answer
    must come from the paragraph that actually states the deadline.
    """
    answer = ExtractiveAnswerer().answer(
        "What is the deadline for notifying a personal data breach?", _contexts()
    )
    assert not answer.abstained
    assert "72 hours" in answer.text


def test_extractive_abstains_on_single_word_coincidence():
    """Regression found by container smoke testing.

    "rules for medical device certification" shares only the word "rules" with
    "Classification rules for high-risk AI systems". A count-based threshold
    answered; requiring a fraction of the question's terms abstains.
    """
    ctx = [
        ScoredChunk(
            chunk=Chunk(
                chunk_id="ai::0",
                doc_id="ai",
                text="Classification rules for high-risk AI systems apply to providers.",
                ordinal=0,
            ),
            score=1.0,
        )
    ]
    answer = ExtractiveAnswerer().answer(
        "What are the rules for medical device certification?", ctx
    )
    assert answer.abstained
    assert answer.citations == []


def test_extractive_falls_back_to_short_sentences_when_only_option():
    short_ctx = [
        ScoredChunk(
            chunk=Chunk(chunk_id="d::0", doc_id="d", text="Breach notice rules.", ordinal=0),
            score=1.0,
        )
    ]
    answer = ExtractiveAnswerer(min_sentence_tokens=50).answer("breach notice", short_ctx)
    # Nothing clears the threshold, so the reserve is used rather than abstaining.
    assert not answer.abstained
    assert "Breach notice rules." in answer.text


def test_extractive_is_deterministic():
    contexts = _contexts()
    a = ExtractiveAnswerer().answer("notify supervisory authority", contexts)
    b = ExtractiveAnswerer().answer("notify supervisory authority", contexts)
    assert a.text == b.text


# --- metrics ----------------------------------------------------------------


def test_recall_and_precision():
    assert recall_at_k(["a", "b", "c"], {"a", "d"}, 3) == 0.5
    assert precision_at_k(["a", "b"], {"a"}, 2) == 0.5


def test_recall_zero_when_nothing_relevant():
    assert recall_at_k(["a"], set(), 3) == 0.0


def test_reciprocal_rank_positions():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_ndcg_is_one_for_perfect_ranking_and_bounded():
    assert abs(ndcg_at_k(["a", "b", "c"], {"a", "b"}, 3) - 1.0) < 1e-9
    value = ndcg_at_k(["c", "a"], {"a", "b"}, 2)
    assert 0.0 <= value <= 1.0


def test_ndcg_bounded_when_relevant_exceeds_k():
    value = ndcg_at_k(["a", "b"], {"a", "b", "c", "d"}, 2)
    assert 0.0 <= value <= 1.0


def test_precision_rejects_non_positive_k():
    try:
        precision_at_k(["a"], {"a"}, 0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for k=0")


def test_citation_grounding_detects_invented_citation():
    assert citation_grounding(["a", "b"], ["a", "b"]) == 1.0
    assert citation_grounding(["a", "zz"], ["a", "b"]) == 0.5
    assert citation_grounding([], ["a"]) == 1.0


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    lo, hi = bootstrap_ci(values)
    assert bootstrap_ci(values) == (lo, hi)
    assert lo <= sum(values) / len(values) <= hi


def test_bootstrap_ci_empty():
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_evaluate_retrieval_shape():
    report = evaluate_retrieval([(["a", "b"], {"a"}), (["c"], {"a"})], k=5)
    assert report["n_queries"] == 2.0
    assert "recall@5" in report and "mrr" in report


# --- pipeline and API -------------------------------------------------------


def _pipeline() -> RagPipeline:
    # ":memory:" keeps each test independent of any on-disk database.
    pipeline = RagPipeline(Settings(corpus_dir="data/corpus", db_path=":memory:"))
    pipeline.ingest_text("gdpr", TEXT)
    return pipeline


def test_pipeline_ingest_and_query():
    pipeline = _pipeline()
    assert len(pipeline.retriever) > 0
    answer = pipeline.query("How many hours to notify?")
    assert answer.citations or answer.abstained


def test_pipeline_stats_reports_backends():
    stats = _pipeline().stats()
    embedder = stats["embedder"]
    assert embedder["provider"] == "hashing"
    # The report must say the vectors are not semantic, so a lexical score can
    # never be mistaken for a dense one.
    assert embedder["semantic"] is False
    assert stats["chunks_indexed"] > 0


def test_settings_redacts_api_key():
    public = Settings(anthropic_api_key="secret-value").public_dict()
    assert public["anthropic_api_key"] == "set"
    assert "secret-value" not in str(public)


def test_ingest_directory_missing_raises():
    try:
        RagPipeline(Settings(corpus_dir="does/not/exist")).ingest_directory()
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_api_endpoints():
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"    (skipped: {exc})")
        return

    from rag_compliance.api import create_app

    client = TestClient(create_app(Settings(), pipeline=_pipeline()))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    query = client.post("/query", json={"question": "How many hours to notify a breach?"})
    assert query.status_code == 200
    assert "answer" in query.json()

    # Validation: too short for the min_length constraint.
    assert client.post("/query", json={"question": "hi"}).status_code == 422

    ingest = client.post("/ingest", json={"doc_id": "x", "text": "Article 5 Some duty applies."})
    assert ingest.status_code == 200
    assert ingest.json()["chunks_indexed"] > 0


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
