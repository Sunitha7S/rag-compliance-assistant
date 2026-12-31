# RAG Compliance Assistant

**Grounded question answering over EU regulatory text (GDPR, AI Act), in English and German.**
Every answer cites the article it came from — or the system refuses to answer.

[![Live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://rag-compliance-assistant-dnz2.onrender.com)
[![CI](https://github.com/Sunitha7S/rag-compliance-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunitha7S/rag-compliance-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-104%20passing-brightgreen)
![Ruff](https://img.shields.io/badge/lint-ruff%20clean-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

## ▶ [Try it live](https://rag-compliance-assistant-dnz2.onrender.com)

Ask a question in the browser — no setup, no API key.
*Free Render instance: it sleeps after 15 minutes idle, so the first request takes about a minute to wake.*

<!-- Capture per docs/demo-assets.md, then delete this comment.
![The demo answering a GDPR question, with the passage behind every citation](docs/images/demo.png)
-->

**At a glance**

- **Retrieval is measured, not asserted** — 20-question bilingual golden set, ablation across BM25 / dense / hybrid, paired bootstrap, and a regression gate that fails CI on drift.
- **It refuses rather than guesses** — an answer with no valid citation is marked `abstained` by construction; abstention is scored on questions the corpus cannot answer.
- **It ships** — multi-stage non-root image, health/readiness split, rate limiting, security headers, deployed and reachable at the link above.
- **104 tests**, and the retrieval core passes with nothing installed but the standard library — CI proves it by uninstalling everything.

And when the corpus cannot support an answer:

<!-- Capture per docs/demo-assets.md, then delete this comment.
![An out-of-corpus question returning an abstention with no citations](docs/images/abstain.png)
-->

The API underneath:

```bash
curl -X POST $HOST/query -H 'content-type: application/json' \
  -d '{"question":"What is the deadline for notifying a personal data breach?"}'
```
```json
{ "answer": "In the case of a personal data breach, the controller shall ... not later
             than 72 hours after having become aware of it ... [1]",
  "abstained": false,
  "citations": [{ "label": "gdpr_excerpt Art. 33(1)", "chunk_id": "gdpr_excerpt::0" }],
  "latency_ms": 4.1, "request_id": "a3f9c1d20b74" }
```

Citation markers are renumbered to index the `citations` array, so `[1]` in the
prose always resolves to `citations[0]` — and a marker the retriever cannot
support is stripped from the text rather than left pointing at nothing.

---

## Measured results

![Retrieval benchmark](docs/images/retrieval-benchmark.svg)

20-question bilingual golden set (18 answerable, 2 deliberately unanswerable),
relevance labelled at article level, real `paraphrase-multilingual-MiniLM-L12-v2`.
Reproduce with `make ablation-dense`.

| Variant | recall@5 | MRR | nDCG@5 | DE hit-rate | EN hit-rate |
|---|---|---|---|---|---|
| BM25 only | 0.833 | 0.778 | 0.792 | **0.250** | 1.000 |
| **Dense only** | **1.000** | **0.972** | **0.979** | **1.000** | 1.000 |
| Hybrid (RRF) | 1.000 | 0.944 | 0.959 | 1.000 | 1.000 |

`citation grounding = 1.000` · `abstention on unanswerable = 1.000`

### The finding — including where it contradicts my own design

**Lexical retrieval fails cross-lingually.** BM25 answers **25%** of the German
questions against an English corpus; a multilingual dense model answers **100%**.

**Hybrid fusion does *not* beat dense alone here — it slightly hurts.**
Dense-only leads on MRR (0.972 vs 0.944) and nDCG (0.979 vs 0.959).

An earlier version of this README claimed hybrid was the winner. That claim came
from benchmarking against the built-in *hashing* embedder, where both arms were
measuring lexical overlap and the fusion combined two views of one signal.
Swapping in a real model reversed it. A paired bootstrap over per-query
differences confirms there is nothing left to claim:

```
hybrid vs dense_only : mean diff +0.000, 95% CI [+0.000, +0.000] -> not significant
hybrid vs bm25_only  : mean diff +0.167, 95% CI [+0.000, +0.333] -> not significant
```

**The benchmark has also saturated** — both reach recall 1.000 at n=18, so it can
no longer discriminate between them. Both tables and the full post-mortem are in
[`docs/evaluation.md`](docs/evaluation.md), kept as a worked example of how a
weak baseline manufactures a positive result.

### Cross-lingual retrieval works; cross-lingual *answering* needs the LLM

A German question against the English corpus retrieves the correct article
(DE hit-rate 1.000 with dense embeddings) — and then the default
`ExtractiveAnswerer` **abstains**, because it selects supporting sentences by
lexical overlap and a German question shares no tokens with English source text.

Retrieval succeeds, generation correctly refuses. Setting `ANTHROPIC_API_KEY`
switches to the LLM answerer, which reads the English context and answers in the
language of the question.

The measured `hit_rate@5_de` covers **retrieval only** and does not capture this,
which is a real gap in the harness: end-to-end answerability per language is not
yet measured. That is on the roadmap and is not claimed as working.

---

## Quickstart

```bash
pip install -e ".[dev]"
make eval      # lexical baseline — no key, no model, no network
make run       # http://localhost:8000
```

Real semantic retrieval (downloads a ~470 MB model once):

```bash
make install-dense
EMBEDDING_PROVIDER=local EMBEDDING_STRICT=true make run
make ablation-dense
```

Full stack with a persistent vector store: `docker compose up --build`

---

## Architecture

```mermaid
graph LR
    C["client"] --> MW["size limit<br/>rate limit"] --> API["FastAPI"]
    API --> CH["chunker<br/>article-aware"] --> DS[("SQLite<br/>source of truth")]
    DS -.->|rebuilt at startup| BM["BM25"]
    DS -.->|rebuilt at startup| VS[("vectors<br/>memory or Qdrant")]
    API --> R["RRF fusion"]
    BM --> R
    VS --> R
    R -->|resolve ids| DS
    R --> G["answerer<br/>cites or abstains"] --> C

    classDef truth fill:#1f6f3f,stroke:#0d3b21,color:#fff
    class DS truth
```

Four detailed diagrams — components, request flow, retrieval, evaluation gate —
in [`docs/architecture.md`](docs/architecture.md).

### Decisions worth defending in an interview

**Vectors are a derived index, never a source of truth.** Chunks live in SQLite;
BM25 and the vector store are rebuilt from it at startup. That is what makes
restart behaviour correct by construction instead of by keeping three structures
in sync by hand — and it removes orphaned vectors, since every hit is resolved
against the document store.

**RRF instead of weighted score fusion.** BM25 scores are unbounded and
corpus-dependent; cosine is bounded. Mixing them numerically needs a
per-corpus normalisation that breaks silently when either distribution shifts.
RRF fuses on rank and needs no tuning.

**Structure-aware chunking.** Fixed-size chunking splits an article from its own
numbering, making the passage impossible to cite. Segments follow article and
paragraph structure; windowed children inherit their parent's labels.

**Relevance labelled at article level.** Chunk ids move whenever the chunker
changes; chunk-level labels would rot silently and make the benchmark
unfalsifiable.

**Abstention is measured, not assumed.** Two golden questions are answerable from
neither document. Answers carrying no valid citation are marked `abstained` by
construction, and a citation index the retriever cannot support is dropped from
the citation list *and* from the prose — a marker left pointing at nothing is a
different kind of hallucination, not a cosmetic defect.

**A fallback that lies is worse than a crash.** If the embedding provider fails
to load, the substitution is logged, recorded in `fallback_reason`, and exposed
in `/health`. Benchmarks run `strict=true` and fail instead — a lexical score
must never be published under a dense label.

---

## Production engineering

| Concern | Implementation |
|---|---|
| Durability | SQLite document store; survives restart, verified in CI by restarting the container |
| Request limits | 413 above `MAX_REQUEST_BYTES`, enforced in raw ASGI so the body is counted, not consumed |
| Rate limiting | per-source token bucket in a bounded LRU; 429 + `Retry-After`. Behind a proxy the source is the balancer unless `TRUSTED_PROXY_HOPS` is set — read from the *right* of `X-Forwarded-For`, because the left of it is whatever the caller typed |
| Response headers | `nosniff`, `DENY`, `no-referrer`, and a CSP whose hashes are derived from the demo page at startup, so it needs no `unsafe-inline` |
| Config safety | validated at startup — a bad value exits with reasons, not a broken first request |
| Health | `/health` (liveness, secrets redacted) vs `/ready` (503 while the index is empty) |
| Observability | `x-request-id` on every response and log line |
| Container | multi-stage, non-root uid 10001, healthcheck, `/app/state` volume |
| Demo page | served from `/` as package data — no build step, no CDN, no external subresource |
| CI | 4 jobs — tests on 3.11/3.12, retrieval regression gate, Docker build + root-path + 413 + restart-durability probe, compose stack against Qdrant |

Deployment: [`render.yaml`](render.yaml) blueprint (free tier, Frankfurt) ·
[`fly.toml`](fly.toml) · guide in [`docs/deployment.md`](docs/deployment.md)

**The free plan has no persistent disk.** The corpus is baked into the image and
re-ingested at startup, so the demo always comes back fully functional; only
documents added through `/ingest` are lost on restart. Pointing `DB_PATH` at a
mounted volume makes them durable with no code change — which is what the compose
stack runs and what the CI restart probe verifies. Render was chosen over Hugging
Face Spaces, Fly, Railway, Koyeb and Cloud Run because it is the only one of them
still free without a credit card; the comparison is in
[`docs/deployment.md`](docs/deployment.md#choosing-the-platform).

## What this does not do

- **The live demo is lexical, not semantic.** The 512 MB free instance cannot hold
  the multilingual model the benchmark above was measured with, so the hosted
  demo runs the hashing embedder and abstains on cross-lingual questions. The
  numbers in this README come from a local run with the real model; `/health`
  always reports which embedder is actually serving.
- **No answer-correctness metric.** Grounding proves citations point at retrieved
  passages, not that the answer is right — that needs a judge with measured
  inter-rater agreement.
- **No end-to-end answerability metric per language.** Retrieval is measured by
  language; whether the *answer* is produced is not. The extractive baseline
  abstains on cross-lingual questions (see above).
- **No reranking.** Candidates are fused, not re-scored by a cross-encoder.
- **Small corpus.** Ten articles. The benchmark saturates; expanding it is the
  top roadmap item.
- **Single-writer storage.** Multi-replica needs Qdrant plus a Postgres document
  store behind the same protocol.
- **Not legal advice.** Excerpts are abridged and reformatted.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `EMBEDDING_PROVIDER` | `hashing` | `hashing` \| `local` \| `api` |
| `EMBEDDING_STRICT` | `false` | fail rather than fall back to lexical |
| `DB_PATH` | `data/chunks.db` | durable storage — **mount as a volume** |
| `QDRANT_URL` | unset | unset → in-process exact search |
| `ANTHROPIC_API_KEY` | unset | unset → deterministic extractive answerer |
| `RATE_LIMIT_ENABLED` | `true` | per-source token bucket |
| `TRUSTED_PROXY_HOPS` | `0` | proxies in front of the service; `0` ignores `X-Forwarded-For` |

Full list in [`.env.example`](.env.example).

## Layout

```
src/rag_compliance/
  chunking.py     article/paragraph-aware segmentation
  bm25.py         Okapi BM25, implemented directly
  embeddings.py   local · api · hashing providers, with caching
  docstore.py     SQLite — the source of truth
  store.py        vector index: in-memory exact, or Qdrant
  retrieval.py    hybrid retrieval and RRF fusion
  generation.py   extractive + LLM answerers, citation enforcement
  pipeline.py     ingestion → retrieval → answering
  api.py          FastAPI surface        security.py  limits + headers
  serve.py        ASGI entry point       config.py    settings + validation
  static/         index.html — the browsable demo, no build step, no CDN
eval/             golden_set · metrics · run_eval · plot_results · baseline.json
tests/            104 tests, runnable with or without pytest
docs/             architecture · evaluation · deployment · demo-assets · german-market-gap · learning-notes
```

MIT licensed. Corpus excerpts from GDPR (2016/679) and the AI Act (2024/1689).
Code by [Sunitha](https://github.com/Sunitha7S).
