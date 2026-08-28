# Evaluation methodology

What this harness measures, what it deliberately does not, and how to read the
numbers honestly.

## What is measured

**Retrieval** — recall@5, precision@5, MRR, nDCG@5, hit-rate, reported overall
and split by question language.

**Grounding** — `citation_grounding`: the share of citations pointing at a
passage that was actually retrieved. Below 1.0 means the generator invented a
citation. This needs no judge model, so it runs on every CI build.

**Abstention** — the share of unanswerable questions that are correctly refused.

## Why relevance is labelled at article level

Chunk ids are a function of the chunker. Change `chunk_max_words` and every id
shifts, so chunk-level labels silently stop matching and the benchmark reports a
regression that is really a relabelling. Article labels (`gdpr_excerpt::33`)
survive chunking changes, which means the harness keeps measuring retrieval
quality rather than chunker stability.

## Why a confidence interval

18 answerable questions is a small sample. A recall difference of 0.02 between
two runs is noise, not improvement. The percentile bootstrap over query-level
scores gives the interval within which the true mean plausibly sits; it uses a
fixed seed and a deterministic generator so a published interval is reproducible
across machines and Python versions.

The interval is wide — `[0.833, 1.000]` at n=18. That is the honest consequence
of a small golden set, and it is reported rather than hidden. Expanding the
golden set is the single most valuable next step for this harness.

## The embedding-backend caveat

The default `HashingEmbedder` is feature hashing over token unigrams and
bigrams. It captures **lexical overlap, not semantics**. A paraphrased question
sharing no vocabulary with its answer will not be retrieved by it.

This matters for reading the ablation. "Dense only" scoring 0.889 does not mean
a semantic model scores 0.889 — it means *this* hashing backend does. Two
consequences:

1. The German hit-rate gap (BM25 0.25 vs dense 0.75) is real but is driven by
   character- and bigram-level overlap, not by cross-lingual semantics. A true
   multilingual model should widen the gap further.
2. The hybrid result is a **lower bound**. Swapping in
   `sentence-transformers` via `PREFER_DENSE=true` should improve dense and
   hybrid rows and leave BM25 unchanged.

Quantifying that gap is on the roadmap and is not yet done. Until it is, no
claim is made about semantic retrieval quality.

## What is not measured

- **Answer correctness.** Grounding checks that citations point at retrieved
  passages, not that the answer is factually right. That needs either human
  judgement or an LLM judge with measured inter-rater agreement.
- **Latency under load.** Single-request latency is reported per query; there is
  no load test.
- **Approximate-search recall.** The default store does exact search, so ANN
  recall is not a confounder. Switching to Qdrant introduces one, and the gate
  would need re-baselining.

## Regression gate

`eval/baseline.json` is committed. `python -m eval.run_eval --gate` fails when a
gated metric drops beyond tolerance:

| Metric | Tolerance |
|---|---|
| `recall@5` | 0.03 |
| `mrr` | 0.03 |
| `abstention_rate` | 0.10 |

Tolerances are above bootstrap noise so the gate catches real regressions rather
than firing on resampling variance. Re-baseline deliberately with
`--update-baseline` and say why in the commit message.

## Reproducing

```bash
make eval        # headline metrics + gate comparison
make ablation    # the three-row table in the README
```

Both are deterministic: fixed bootstrap seed, deterministic embedder, and
id-based tie-breaking in every sort, so ranking never depends on dictionary
ordering.
