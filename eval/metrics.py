"""Retrieval and grounding metrics, implemented from first principles.

Dependency-free on purpose: the evaluation harness must be runnable in CI and on
a machine with nothing installed, and a metric you cannot read the source of is
a metric you cannot defend in review.

Every function takes ``retrieved`` as a ranked list of chunk or document ids and
``relevant`` as the set of ids judged relevant for that query.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant items that appear in the top ``k``.

    Returns 0.0 when nothing is relevant, so an unanswerable query cannot
    inflate the mean.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    hits = len(relevant_set.intersection(retrieved[:k]))
    return hits / len(relevant_set)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top ``k`` that is relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant_set = set(relevant)
    window = retrieved[:k]
    if not window:
        return 0.0
    return len(relevant_set.intersection(window)) / len(window)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant item, else 0.

    This is the metric that matters most for a citing assistant: users read the
    first passage, so burying the right article at rank 5 is close to failing.
    """
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def dcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Binary-gain DCG with the standard log2(rank + 1) discount."""
    relevant_set = set(relevant)
    return sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if item in relevant_set
    )


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """DCG normalised by the best achievable ordering.

    The ideal DCG uses ``min(len(relevant), k)`` items, so nDCG stays in [0, 1]
    even when a query has more relevant passages than ``k`` slots.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant_set), k) + 1))
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved, relevant_set, k) / ideal


def hit_rate(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant item is in the top ``k``."""
    return 1.0 if set(relevant).intersection(retrieved[:k]) else 0.0


def citation_grounding(cited_ids: Iterable[str], retrieved_ids: Iterable[str]) -> float:
    """Share of citations that point at a passage actually retrieved.

    A value below 1.0 means the generator invented a citation. This is the
    cheapest possible faithfulness check and it needs no judge model, so it runs
    on every CI build rather than only when an API key is present.
    """
    cited = list(cited_ids)
    if not cited:
        return 1.0  # vacuously grounded: nothing was claimed
    allowed = set(retrieved_ids)
    return sum(1 for c in cited if c in allowed) / len(cited)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(
    values: Sequence[float],
    *,
    iterations: int = 2000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean.

    A single mean over 20 evaluation questions is noise; the interval is what
    makes "retrieval improved" a defensible claim rather than a hopeful one.
    Uses a fixed seed so a reported interval is reproducible.
    """
    if not values:
        return (0.0, 0.0)

    # Deterministic LCG: avoids importing random and keeps results stable
    # across Python versions, which matters for a committed benchmark file.
    state = seed
    n = len(values)
    means: list[float] = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            state = (1103515245 * state + 12345) % (1 << 31)
            total += values[state % n]
        means.append(total / n)

    means.sort()
    lo = means[int((alpha / 2) * iterations)]
    hi = means[min(int((1 - alpha / 2) * iterations), iterations - 1)]
    return (lo, hi)


def paired_bootstrap(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    iterations: int = 5000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> dict[str, float]:
    """Compare two systems on the *same* queries, resampling query indices.

    This is the correct test for "is A better than B" when both were run over one
    evaluation set. Comparing two independent confidence intervals is not: those
    intervals include between-query variance that is shared by both systems and
    therefore cancels. Resampling the *paired differences* removes it, which is
    why a difference can be significant here even when the two intervals overlap.

    Returns the mean difference, its interval, and the share of resamples where A
    beat B. The difference is significant at ``alpha`` when the interval excludes
    zero.
    """
    if len(a_scores) != len(b_scores):
        raise ValueError(f"paired inputs must match: {len(a_scores)} != {len(b_scores)}")
    n = len(a_scores)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_a_better": 0.0,
                "significant": 0.0, "n": 0.0}

    diffs = [a - b for a, b in zip(a_scores, b_scores, strict=True)]
    observed = sum(diffs) / n

    state = seed
    means: list[float] = []
    wins = 0
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            state = (1103515245 * state + 12345) % (1 << 31)
            total += diffs[state % n]
        resampled = total / n
        means.append(resampled)
        if resampled > 0:
            wins += 1

    means.sort()
    lo = means[int((alpha / 2) * iterations)]
    hi = means[min(int((1 - alpha / 2) * iterations), iterations - 1)]
    return {
        "mean_diff": observed,
        "ci_low": lo,
        "ci_high": hi,
        "p_a_better": wins / iterations,
        # Significant when the interval sits entirely on one side of zero.
        "significant": 1.0 if (lo > 0.0 or hi < 0.0) else 0.0,
        "n": float(n),
    }


def evaluate_retrieval(
    results: Sequence[tuple[Sequence[str], Iterable[str]]], k: int = 5
) -> dict[str, float]:
    """Aggregate retrieval metrics over ``(retrieved, relevant)`` pairs."""
    recalls = [recall_at_k(r, rel, k) for r, rel in results]
    precisions = [precision_at_k(r, rel, k) for r, rel in results]
    rrs = [reciprocal_rank(r, rel) for r, rel in results]
    ndcgs = [ndcg_at_k(r, rel, k) for r, rel in results]
    hits = [hit_rate(r, rel, k) for r, rel in results]

    lo, hi = bootstrap_ci(recalls)
    return {
        f"recall@{k}": mean(recalls),
        f"recall@{k}_ci_low": lo,
        f"recall@{k}_ci_high": hi,
        f"precision@{k}": mean(precisions),
        f"ndcg@{k}": mean(ndcgs),
        f"hit_rate@{k}": mean(hits),
        "mrr": mean(rrs),
        "n_queries": float(len(results)),
    }
