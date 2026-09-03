"""Evaluation harness with a regression gate.

Run it directly::

    python -m eval.run_eval                 # report only
    python -m eval.run_eval --gate          # fail the build on regression
    python -m eval.run_eval --ablation      # BM25 vs dense vs hybrid

The gate is what makes this a harness rather than a demo: it compares the run
against ``eval/baseline.json`` and exits non-zero when a headline metric drops
by more than a tolerance. CI runs it on every push, so a change that quietly
degrades retrieval fails before it is merged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python eval/run_eval.py` as well as `python -m eval.run_eval`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.golden_set import GOLDEN_SET, GoldenQuery, answerable, unanswerable  # noqa: E402
from eval.metrics import evaluate_retrieval, mean, paired_bootstrap, recall_at_k  # noqa: E402
from rag_compliance.config import Settings  # noqa: E402
from rag_compliance.pipeline import RagPipeline  # noqa: E402
from rag_compliance.retrieval import RetrievalConfig  # noqa: E402

BASELINE_PATH = Path(__file__).resolve().parent / "baseline.json"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

# Headline metrics the gate protects, and how far each may fall before failing.
GATED_METRICS = {"recall@5": 0.03, "mrr": 0.03, "abstention_rate": 0.10}


def _retrieved_articles(pipeline: RagPipeline, query: GoldenQuery, k: int) -> list[str]:
    """Return retrieved passages as ``doc::article`` ids, in rank order."""
    scored = pipeline.retriever.retrieve(query.question, top_k=k)
    out: list[str] = []
    for item in scored:
        article = item.chunk.article or f"_ord{item.chunk.ordinal}"
        key = f"{item.chunk.doc_id}::{article}"
        if key not in out:  # dedupe: several chunks may share one article
            out.append(key)
    return out


def build_pipeline(
    config: RetrievalConfig | None = None, provider: str | None = None
) -> RagPipeline:
    """Build a pipeline over a throwaway document store.

    ``db_path=":memory:"`` keeps each evaluation run independent of whatever a
    local or deployed instance has ingested; a benchmark that silently measured
    a developer's leftover documents would not be reproducible.

    ``embedding_strict=True`` is the important flag: if the requested provider
    cannot load, the run fails instead of quietly publishing hashing scores under
    a dense label.
    """
    from dataclasses import replace

    settings = Settings.from_env()
    settings = replace(settings, db_path=":memory:")
    if provider is not None:
        settings = replace(settings, embedding_provider=provider, embedding_strict=True)

    pipeline = RagPipeline(settings)
    if config is not None:
        pipeline.retriever.config = config
    pipeline.ingest_directory()
    return pipeline


def per_query_recall(pipeline: RagPipeline, k: int = 5) -> list[float]:
    """Per-query recall@k, in golden-set order, for paired significance tests."""
    scores = []
    for query in answerable():
        retrieved = _retrieved_articles(pipeline, query, k)
        relevant = {f"{query.doc_id}::{a}" for a in query.relevant_articles}
        scores.append(recall_at_k(retrieved, relevant, k))
    return scores


def evaluate(pipeline: RagPipeline, k: int = 5) -> dict[str, object]:
    """Run the golden set and return a metrics report."""
    pairs: list[tuple[list[str], set[str]]] = []
    per_language: dict[str, list[float]] = {}
    grounding: list[float] = []

    for query in answerable():
        retrieved = _retrieved_articles(pipeline, query, k)
        relevant = {f"{query.doc_id}::{a}" for a in query.relevant_articles}
        pairs.append((retrieved, relevant))

        hit = 1.0 if relevant.intersection(retrieved) else 0.0
        per_language.setdefault(query.language, []).append(hit)

        answer = pipeline.query(query.question, top_k=k)
        retrieved_ids = {s.chunk.chunk_id for s in answer.retrieved}
        cited_ids = [c.chunk_id for c in answer.citations]
        grounding.append(
            1.0 if all(c in retrieved_ids for c in cited_ids) else 0.0
        )

    report: dict[str, object] = dict(evaluate_retrieval(pairs, k=k))

    # Abstention is measured only on the unanswerable queries: the correct
    # behaviour there is to refuse, and a system that answers anyway is worse
    # than one that retrieves poorly.
    abstentions = [
        1.0 if pipeline.query(q.question, top_k=k).abstained else 0.0 for q in unanswerable()
    ]
    report["abstention_rate"] = mean(abstentions)
    report["citation_grounding"] = mean(grounding)
    for language, hits in sorted(per_language.items()):
        report[f"hit_rate@{k}_{language}"] = mean(hits)

    info = pipeline.embedder_info
    report["embedding_provider"] = info.provider
    report["embedding_model"] = info.model
    report["embedding_semantic"] = info.semantic
    if info.fallback_reason:
        report["embedding_fallback"] = info.fallback_reason
    report["store"] = pipeline.store_name
    report["answerer"] = pipeline.answerer.name
    report["chunks_indexed"] = len(pipeline.retriever)
    return report


def run_ablation(k: int = 5, provider: str | None = None) -> dict[str, dict[str, object]]:
    """Compare BM25-only, dense-only and hybrid on the same golden set.

    This is the table that shows hybrid retrieval was measured rather than
    assumed. If hybrid does not beat both single retrievers here, the fusion is
    not earning its complexity and should be removed.

    Every variant is also compared to hybrid with a **paired bootstrap**, because
    the headline means alone cannot tell a real improvement from a one-query
    coincidence on a set this size.
    """
    variants = {
        "bm25_only": RetrievalConfig(top_k=k, use_bm25=True, use_dense=False),
        "dense_only": RetrievalConfig(top_k=k, use_bm25=False, use_dense=True),
        "hybrid_rrf": RetrievalConfig(top_k=k, use_bm25=True, use_dense=True),
    }

    out: dict[str, dict[str, object]] = {}
    recalls: dict[str, list[float]] = {}
    for name, config in variants.items():
        pipeline = build_pipeline(config, provider=provider)
        out[name] = evaluate(pipeline, k=k)
        recalls[name] = per_query_recall(pipeline, k=k)

    for name in ("bm25_only", "dense_only"):
        out["hybrid_rrf"][f"paired_vs_{name}"] = paired_bootstrap(
            recalls["hybrid_rrf"], recalls[name]
        )
    return out


def _fmt(value: object) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def print_report(title: str, report: dict[str, object]) -> None:
    print(f"\n=== {title} ===")
    scalars = {k: v for k, v in report.items() if not isinstance(v, dict)}
    width = max(len(k) for k in scalars) if scalars else 10
    for key, value in scalars.items():
        print(f"  {key:<{width}}  {_fmt(value)}")

    for key, value in report.items():
        if isinstance(value, dict) and key.startswith("paired_vs_"):
            verdict = "SIGNIFICANT" if value["significant"] else "not significant"
            print(
                f"  {key}: mean diff {value['mean_diff']:+.3f} "
                f"95% CI [{value['ci_low']:+.3f}, {value['ci_high']:+.3f}] "
                f"-> {verdict}"
            )


def check_gate(report: dict[str, object]) -> int:
    """Compare against the committed baseline. Returns a process exit code."""
    if not BASELINE_PATH.exists():
        print(f"\nNo baseline at {BASELINE_PATH.name}; writing current run as the baseline.")
        BASELINE_PATH.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return 0

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    failures: list[str] = []
    print("\n=== regression gate ===")
    for metric, tolerance in GATED_METRICS.items():
        if metric not in baseline or metric not in report:
            continue
        before, after = float(baseline[metric]), float(report[metric])
        delta = after - before
        status = "FAIL" if delta < -tolerance else "ok"
        if status == "FAIL":
            failures.append(f"{metric}: {before:.3f} -> {after:.3f} (delta {delta:+.3f})")
        print(f"  {metric:<20} {before:.3f} -> {after:.3f}  ({delta:+.3f})  [{status}]")

    if failures:
        print("\nREGRESSION DETECTED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nAll gated metrics within tolerance.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and grounding.")
    parser.add_argument("--k", type=int, default=5, help="cutoff for the @k metrics")
    parser.add_argument("--gate", action="store_true", help="fail on regression vs baseline")
    parser.add_argument("--ablation", action="store_true", help="compare retrieval variants")
    parser.add_argument("--update-baseline", action="store_true", help="overwrite the baseline")
    parser.add_argument(
        "--provider",
        choices=["hashing", "local", "api"],
        help="embedding provider; forces strict mode so a failed load is an error",
    )
    args = parser.parse_args(argv)

    print(f"Golden set: {len(GOLDEN_SET)} queries "
          f"({len(answerable())} answerable, {len(unanswerable())} unanswerable)")

    if args.ablation:
        results = run_ablation(k=args.k, provider=args.provider)
        for name, report in results.items():
            print_report(name, report)
        RESULTS_PATH.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
        print(f"\nWrote {RESULTS_PATH.name}")
        return 0

    report = evaluate(build_pipeline(provider=args.provider), k=args.k)
    print_report("hybrid retrieval", report)
    RESULTS_PATH.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    if args.update_baseline:
        BASELINE_PATH.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        print(f"\nUpdated {BASELINE_PATH.name}")
        return 0

    return check_gate(report) if args.gate else 0


if __name__ == "__main__":
    raise SystemExit(main())
