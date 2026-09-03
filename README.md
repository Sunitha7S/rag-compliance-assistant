# RAG Compliance Assistant

**Grounded, citable question answering over EU regulatory texts (GDPR, EU AI Act) — in English and German.**

Every answer is traceable to the article it came from, the retriever is measured
rather than assumed, and the system abstains when the corpus does not support an
answer.

[![CI](https://github.com/Sunitha7S/rag-compliance-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunitha7S/rag-compliance-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-47%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Measured results

A 20-question bilingual golden set (18 answerable, 2 deliberately unanswerable),
relevance labelled at article level. Reproduce with `make ablation-dense`.

**With a real multilingual embedding model**
(`paraphrase-multilingual-MiniLM-L12-v2`, 384-dim):

| Variant | recall@5 | MRR | nDCG@5 | DE hit-rate | EN hit-rate |
|---|---|---|---|---|---|
| BM25 only | 0.833 | 0.778 | 0.792 | **0.250** | 1.000 |
| **Dense only** | **1.000** | **0.972** | **0.979** | **1.000** | 1.000 |
| Hybrid (RRF) | 1.000 | 0.944 | 0.959 | 1.000 | 1.000 |

`citation grounding = 1.000` · `abstention on unanswerable = 1.000`

### What this actually shows — including where it contradicts the design

**1. Lexical retrieval fails cross-lingually.** BM25 answers only **25%** of the
German questions against an English corpus, because a German query and an
English article share almost no tokens. A multilingual dense model takes that to
**100%**. This is the result that justifies the whole retrieval layer.

**2. Hybrid fusion does *not* beat dense alone here — it slightly hurts.**
Dense-only leads hybrid on MRR (0.972 vs 0.944) and nDCG (0.979 vs 0.959).
Fusing an unhelpful lexical ranking back in pushes correct passages down.

A paired bootstrap over per-query recall confirms there is nothing to claim:

```
hybrid vs dense_only : mean diff +0.000, 95% CI [+0.000, +0.000] -> not significant
hybrid vs bm25_only  : mean diff +0.167, 95% CI [+0.000, +0.333] -> not significant
```

An earlier version of this README claimed hybrid was the winner. That claim came
from benchmarking against the *hashing* embedder, where BM25 and a lexical
"dense" retriever were measuring nearly the same signal. Swapping in a real
model reversed it. The old table is preserved in
[`docs/evaluation.md`](docs/evaluation.md) as a worked example of how a weak
baseline can manufacture a positive result.

**3. The benchmark has saturated and can no longer discriminate.** Dense and
hybrid both hit recall 1.000 — at n=18 there is no headroom left to measure an
improvement in. Expanding the corpus and the golden set is the top roadmap item,
and until then no ranking claim between these two is defensible.

> Why hybrid retrieval is still in the codebase: this corpus is small, clean and
> semantically homogeneous, which is close to the best case for a dense model.
> Lexical matching earns its place on exact identifiers — article numbers, defined
> terms, rare acronyms — which this golden set barely tests. It stays behind a
> flag, off the recommended path, with the measurement that says so.

Numbers from the `hashing` provider are in
[`eval/results_hashing.json`](eval/results_hashing.json); the dense run is in
[`eval/results_local_dense.json`](eval/results_local_dense.json). CI gates on the
hashing provider because it is deterministic and needs no model download — it
guards pipeline logic, not model quality.

---

## Quickstart

No API key, no model download, no network:

```bash
git clone https://github.com/Sunitha7S/rag-compliance-assistant
cd rag-compliance-assistant
pip install -e ".[dev]"
make eval          # lexical baseline, runs anywhere
make run           # serve on http://localhost:8000
```

With real semantic retrieval (downloads a ~470 MB model once):

```bash
make install-dense
EMBEDDING_PROVIDER=local EMBEDDING_STRICT=true make run
make ablation-dense   # reproduces the table above
```

```bash
curl -X POST http://localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"question":"Was sind die Meldefristen bei einer Datenpanne?"}'
```

```json
{
  "question": "Was sind die Meldefristen bei einer Datenpanne?",
  "answer": "The controller shall ... not later than 72 hours after having become aware of it. [1]",
  "abstained": false,
  "citations": [
    { "chunk_id": "gdpr_excerpt::0", "label": "gdpr_excerpt Art. 33(1)", "quote": "In the case of a personal data breach..." }
  ],
  "latency_ms": 4.1
}
```

Full stack with a persistent vector store:

```bash
docker compose up --build     # API + Qdrant
```

---

## Architecture

```
                  ┌───────────────┐
   documents ───► │   chunking    │  structure-aware: keeps Art. 33(1) intact
                  └───────┬───────┘
                          ▼
           ┌──────────────┴──────────────┐
           ▼                             ▼
   ┌───────────────┐            ┌────────────────┐
   │  BM25 index   │            │  vector store  │  in-memory (exact) or Qdrant
   │  (lexical)    │            │    (dense)     │
   └───────┬───────┘            └────────┬───────┘
           └──────────────┬──────────────┘
                          ▼
                 ┌─────────────────┐
                 │  RRF fusion     │  rank-based, no per-corpus tuning
                 └────────┬────────┘
                          ▼
                 ┌─────────────────┐
                 │   answerer      │  extractive (default) or Claude
                 │  cites or abstains
                 └────────┬────────┘
                          ▼
                    Answer + Citations
```

### Design decisions worth defending

**RRF instead of weighted score fusion.** BM25 scores are unbounded and
corpus-dependent; cosine similarity is bounded in `[-1, 1]`. Combining them
numerically needs a normalisation that must be re-tuned per corpus and breaks
silently when either score distribution shifts. RRF fuses on *rank*, so it needs
no tuning. The cost is losing score margin — which is why every result still
carries its per-retriever components for debugging.

**Structure-aware chunking.** Fixed-size chunking is the most common cause of
bad RAG on legal text: it splits an article away from its own numbering, so the
passage can no longer be cited. The chunker segments on article and paragraph
structure first and only windows what is genuinely too long, with children
inheriting their parent's labels so citations survive the split.

**Relevance judged at article level, not chunk level.** Chunk ids change
whenever the chunker changes. Chunk-level labels would rot silently and make the
benchmark unfalsifiable; article labels stay stable across chunking changes.

**Abstention is measured, not assumed.** Two golden-set questions are answerable
from neither document. A system that never abstains gets caught by the harness
instead of in production. Answers carrying no valid citation are marked
`abstained` by construction.

**Hallucinated citations are dropped.** If the generator cites `[7]` when five
passages were supplied, the index is discarded rather than kept — silently
keeping it would corrupt the audit trail. `citation_grounding` measures this on
every run and needs no judge model, so it runs in CI rather than only when an
API key is present.

**The core has no third-party dependencies.** Retrieval, metrics and the
evaluation harness import only the standard library. CI proves it by running the
suite a second time with nothing installed.

---

## Evaluation harness

```bash
make eval        # headline metrics
make ablation    # BM25 vs dense vs hybrid
make gate        # fail the build on regression vs eval/baseline.json
```

The gate compares against a committed baseline and exits non-zero when
`recall@5`, `MRR` or `abstention_rate` fall beyond tolerance. It runs on every
push, so a change that quietly degrades retrieval fails before it merges.

Metrics are implemented from first principles in [`eval/metrics.py`](eval/metrics.py)
— recall@k, precision@k, MRR, nDCG@k, citation grounding, and a percentile
bootstrap CI with a fixed seed. A single mean over 18 questions is noise; the
interval is what makes "retrieval improved" defensible.

---

## Project layout

```
src/rag_compliance/
  chunking.py     structure-aware segmentation for legal text
  bm25.py         Okapi BM25, implemented directly
  embeddings.py   hashing embedder (default) + sentence-transformers backend
  store.py        in-memory exact search + Qdrant, one protocol
  retrieval.py    hybrid retrieval and RRF fusion
  generation.py   extractive + Claude answerers, citation enforcement
  pipeline.py     ingestion → retrieval → answering
  api.py          FastAPI surface (pydantic lives only here)
  serve.py        ASGI entry point; ingests the corpus at startup
eval/
  golden_set.py   20 bilingual queries, article-level relevance labels
  metrics.py      retrieval + grounding metrics, dependency-free
  run_eval.py     harness, ablation, and the regression gate
  baseline.json   committed baseline the gate compares against
tests/            47 tests, runnable with or without pytest
```

## Configuration

Every setting has a working default; see [`.env.example`](.env.example).
`GET /health` returns the effective configuration with secrets redacted.

| Variable | Default | Effect |
|---|---|---|
| `EMBEDDING_PROVIDER` | `hashing` | `hashing` \| `local` \| `api` |
| `EMBEDDING_STRICT` | `false` | fail instead of falling back to lexical |
| `DB_PATH` | `data/chunks.db` | durable chunk storage; **mount as a volume** |
| `TOP_K` / `CANDIDATE_K` | `5` / `20` | returned vs. fused candidates |
| `RRF_K` | `60` | rank-damping constant |
| `QDRANT_URL` | unset | unset → in-process exact search |
| `ANTHROPIC_API_KEY` | unset | unset → deterministic extractive answerer |
| `RATE_LIMIT_ENABLED` | `true` | per-client token bucket |
| `MAX_REQUEST_BYTES` | `1048576` | oversized bodies get 413 |

Configuration is validated at startup: a bad value exits with a listed reason
rather than failing on the first request. See
[`docs/deployment.md`](docs/deployment.md).

## What this does not do

- **No answer-correctness metric.** Grounding verifies citations point at
  retrieved passages, not that the answer is right. That needs a judge with
  measured inter-rater agreement.
- **No reranking.** Candidates are fused, not re-scored by a cross-encoder.
- **Not legal advice.** Corpus excerpts are abridged and reformatted.
- **Single-writer storage.** SQLite; multi-replica deployments need Qdrant for
  vectors and a Postgres document store.
- **No load testing.** Single-request latency is reported; throughput is not
  characterised.

## Roadmap

- [ ] Expand the corpus and golden set until the benchmark stops saturating
- [ ] Cross-encoder reranking over the fused candidate set
- [ ] LLM-as-judge faithfulness scoring with inter-rater agreement
- [ ] Ingestion for EUR-Lex PDF/HTML exports
- [ ] Prometheus metrics and a Grafana panel

## Data & licence

Corpus excerpts are drawn from publicly available EU legislation (GDPR
Regulation 2016/679; AI Act Regulation 2024/1689) and are included for
evaluation. They are abridged and reformatted, and are **not** a legal source of
truth — this project is an engineering demonstration, not legal advice.

MIT licensed. Code by [Sunitha](https://github.com/Sunitha7S).
