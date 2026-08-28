"""Chunking, BM25, fusion and retrieval behaviour.

Tests are plain assert functions with a ``__main__`` runner, so the suite runs
with ``python tests/test_retrieval.py`` on a machine with nothing installed and
is still collected normally by pytest when it is available.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_compliance.bm25 import BM25Index, tokenize
from rag_compliance.chunking import chunk_document, normalise
from rag_compliance.embeddings import HashingEmbedder, cosine
from rag_compliance.retrieval import HybridRetriever, RetrievalConfig, reciprocal_rank_fusion

ARTICLE_TEXT = """\
Article 33 Notification of a personal data breach

1. The controller shall notify the breach within 72 hours after becoming aware of it.

2. The processor shall notify the controller without undue delay.

Article 34 Communication to the data subject

1. The controller shall communicate the breach to the data subject without undue delay.
"""


def test_normalise_collapses_whitespace_and_nbsp():
    assert normalise("a  b\t\tc") == "a b c"
    assert normalise("x\n\n\n\n\ny") == "x\n\ny"


def test_chunker_preserves_article_and_paragraph():
    chunks = chunk_document("gdpr", ARTICLE_TEXT)
    assert chunks, "expected at least one chunk"

    articles = {c.article for c in chunks}
    assert "33" in articles and "34" in articles

    art33 = [c for c in chunks if c.article == "33"]
    paragraphs = {c.paragraph for c in art33}
    assert "1" in paragraphs and "2" in paragraphs

    labelled = next(c for c in art33 if c.paragraph == "1")
    assert labelled.citation_label() == "gdpr Art. 33(1)"
    assert "72 hours" in labelled.text


def test_chunk_ids_are_unique_and_ordinals_dense():
    chunks = chunk_document("gdpr", ARTICLE_TEXT)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_chunker_windows_long_segments_with_overlap():
    long_text = "word " * 500
    chunks = chunk_document("d", long_text, max_words=100, overlap_words=20)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 100 for c in chunks)


def test_chunker_overlap_equal_to_size_still_terminates():
    # overlap is clamped below size; without the clamp the stride would be 0.
    chunks = chunk_document("d", "word " * 50, max_words=10, overlap_words=10)
    assert len(chunks) > 1


def test_chunker_handles_empty_and_whitespace():
    assert chunk_document("d", "") == []
    assert chunk_document("d", "   \n\n  ") == []


def test_tokenize_keeps_umlauts():
    tokens = tokenize("Die Datenschutzbehörde prüft für Meldefristen")
    assert "datenschutzbehörde" in tokens
    assert "meldefristen" in tokens
    # stop-words removed
    assert "die" not in tokens


def test_bm25_ranks_matching_document_first():
    index = BM25Index()
    index.add("a", "the controller shall notify the breach within 72 hours")
    index.add("b", "training and validation data sets shall be representative")
    index.add("c", "human oversight and automation bias")

    hits = index.search("breach notification 72 hours", top_k=3)
    assert hits, "expected BM25 hits"
    assert hits[0][0] == "a"


def test_bm25_idf_never_negative_for_ubiquitous_terms():
    index = BM25Index()
    for i in range(10):
        index.add(f"d{i}", "shall the controller")
    assert index._idf("shall") > 0.0


def test_bm25_empty_index_and_empty_query():
    assert BM25Index().search("anything") == []
    index = BM25Index()
    index.add("a", "some text")
    assert index.search("") == []


def test_bm25_rejects_invalid_parameters():
    for kwargs in ({"k1": -1.0}, {"b": 1.5}, {"b": -0.1}):
        try:
            BM25Index(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(dim=128)
    first = embedder.embed(["personal data breach"])[0]
    second = embedder.embed(["personal data breach"])[0]
    assert first == second
    assert abs(sum(v * v for v in first) - 1.0) < 1e-9


def test_hashing_embedder_similarity_ordering():
    embedder = HashingEmbedder(dim=512)
    query, near, far = embedder.embed(
        [
            "notify the supervisory authority of a data breach",
            "the controller shall notify the supervisory authority of a breach",
            "training data sets shall be representative and complete",
        ]
    )
    assert cosine(query, near) > cosine(query, far)


def test_cosine_rejects_dimension_mismatch():
    try:
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError on dimension mismatch")


def test_rrf_prefers_items_ranked_well_by_both():
    fused = reciprocal_rank_fusion({"a": ["x", "y", "z"], "b": ["y", "x", "z"]}, k=60)
    # y is 2nd and 1st; x is 1st and 2nd -> tie, both above z which is 3rd twice.
    assert fused["z"] < fused["x"]
    assert fused["z"] < fused["y"]


def test_rrf_empty_input():
    assert reciprocal_rank_fusion({}) == {}


def test_retrieval_config_validates():
    bad = [
        {"top_k": 0},
        {"top_k": 10, "candidate_k": 5},
        {"rrf_k": 0},
        {"use_bm25": False, "use_dense": False},
    ]
    for kwargs in bad:
        try:
            RetrievalConfig(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


def _retriever() -> HybridRetriever:
    retriever = HybridRetriever(embedder=HashingEmbedder(dim=512))
    retriever.index(chunk_document("gdpr", ARTICLE_TEXT))
    return retriever


def test_hybrid_retrieval_finds_the_right_article():
    results = _retriever().retrieve("How many hours to notify a breach?", top_k=3)
    assert results
    assert any("72 hours" in r.chunk.text for r in results)


def test_retrieval_reports_score_components():
    results = _retriever().retrieve("notify the supervisory authority", top_k=3)
    assert results
    assert "rrf" in results[0].components
    assert any(key in results[0].components for key in ("bm25", "dense"))


def test_retrieval_empty_query_and_empty_index():
    assert _retriever().retrieve("   ") == []
    empty = HybridRetriever(embedder=HashingEmbedder(dim=64))
    assert empty.retrieve("anything") == []


def test_retrieval_respects_top_k():
    assert len(_retriever().retrieve("notify breach controller", top_k=2)) <= 2


def test_retrieval_is_deterministic():
    retriever = _retriever()
    first = [r.chunk.chunk_id for r in retriever.retrieve("breach notification", top_k=5)]
    second = [r.chunk.chunk_id for r in retriever.retrieve("breach notification", top_k=5)]
    assert first == second


def test_index_rejects_mismatched_vectors():
    from rag_compliance.store import InMemoryVectorStore

    store = InMemoryVectorStore()
    chunks = chunk_document("gdpr", ARTICLE_TEXT)
    try:
        store.upsert(chunks, [[0.0]])
    except ValueError:
        return
    raise AssertionError("expected ValueError on chunk/vector length mismatch")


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
