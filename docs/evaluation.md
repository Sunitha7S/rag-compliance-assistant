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

## How a weak baseline manufactured a false result

This is the most instructive thing in the repository, so it is kept rather than
edited away.

The first version of this project benchmarked only against the built-in
`HashingEmbedder` — feature hashing over unigrams and bigrams, which captures
lexical overlap and not semantics. Against that backend the ablation read:

| Variant | recall@5 | MRR | nDCG@5 | DE hit-rate |
|---|---|---|---|---|
| BM25 only | 0.833 | 0.778 | 0.792 | 0.250 |
| Dense only | 0.889 | 0.733 | 0.773 | 0.750 |
| **Hybrid (RRF)** | **0.944** | **0.780** | **0.821** | 0.750 |

The README concluded that hybrid fusion was doing real work. Running the *same*
golden set against a genuine multilingual model reversed it:

| Variant | recall@5 | MRR | nDCG@5 | DE hit-rate |
|---|---|---|---|---|
| BM25 only | 0.833 | 0.778 | 0.792 | 0.250 |
| **Dense only** | **1.000** | **0.972** | **0.979** | **1.000** |
| Hybrid (RRF) | 1.000 | 0.944 | 0.959 | 1.000 |

Two failures of method produced the original claim:

1. **The "dense" arm was not dense.** Both retrievers were measuring lexical
   overlap, so fusing them combined two views of one signal. The comparison was
   never between lexical and semantic retrieval at all.
2. **No significance test.** Hybrid led dense-only by 0.944 vs 0.889 — one query
   out of 18. Overlapping confidence intervals were reported but not acted on.

The paired bootstrap added in `eval/metrics.py` is the fix for the second. It
resamples *per-query differences* rather than comparing two independent
intervals, which removes the between-query variance both systems share:

```
hybrid vs dense_only : mean diff +0.000, 95% CI [+0.000, +0.000] -> not significant
hybrid vs bm25_only  : mean diff +0.167, 95% CI [+0.000, +0.333] -> not significant
```

Note that the second interval touches zero, so even the large-looking +0.167 is
not a claim this evidence supports.

## The benchmark has saturated

Dense and hybrid both reach recall@5 = 1.000. A metric at its ceiling cannot
distinguish between systems, so this golden set can no longer be used to justify
a retrieval change. Enlarging the corpus and writing harder questions —
paraphrases, cross-references between articles, questions whose answer spans two
articles — is the prerequisite for any future ranking claim.

## Why hybrid retrieval remains in the code

It is off the recommended path, behind a flag, with the measurement that says
so. The corpus here is small, clean and semantically homogeneous, which flatters
a dense model. Lexical matching earns its keep on exact identifiers — article
numbers, defined terms, rare acronyms — which this golden set barely exercises.
Deleting the capability because one saturated benchmark did not reward it would
be as unprincipled as the original claim that it helped.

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
