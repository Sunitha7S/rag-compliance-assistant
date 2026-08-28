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

Retrieval quality on a 20-question bilingual golden set (18 answerable,
2 deliberately unanswerable). Reproduce with `make ablation`.

| Variant | recall@5 | MRR | nDCG@5 | **DE hit-rate** | EN hit-rate |
|---|---|---|---|---|---|
| BM25 only | 0.833 | 0.778 | 0.792 | **0.250** | 1.000 |
| Dense only | 0.889 | 0.733 | 0.773 | 0.750 | 0.929 |
| **Hybrid (RRF)** | **0.944** | **0.780** | **0.821** | 0.750 | 1.000 |

`recall@5 = 0.944, 95% CI [0.833, 1.000]` · `citation grounding = 1.000` ·
`abstention on unanswerable = 1.000`

**The finding worth reading:** lexical retrieval collapses on German questions
against an English corpus — BM25 hit-rate falls to **0.25** while dense holds
**0.75**. Hybrid fusion recovers the German case *without* giving up the
English precision that BM25 contributes. On a bilingual regulatory corpus, the
fusion is not decoration; it is doing measurable work, and the ablation is in CI
so it stays honest.

> Numbers above come from the built-in hashing embedder, which captures lexical
> overlap and not semantics. That is stated plainly because *which backend
> produced a benchmark changes how it should be read* — see
> [`docs/evaluation.md`](docs/evaluation.md).

---

## Quickstart

No API key, no model download, no network:

```bash
git clone https://github.com/Sunitha7S/rag-compliance-assistant
cd rag-compliance-assistant
pip install -e ".[dev]"
make eval          # run the benchmark
make run           # serve on http://localhost:8000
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
| `TOP_K` / `CANDIDATE_K` | `5` / `20` | returned vs. fused candidates |
| `RRF_K` | `60` | rank-damping constant |
| `PREFER_DENSE` | `false` | use sentence-transformers if installed |
| `QDRANT_URL` | unset | unset → in-process exact search |
| `ANTHROPIC_API_KEY` | unset | unset → deterministic extractive answerer |

## Roadmap

- [ ] Cross-encoder reranking over the fused candidate set
- [ ] LLM-as-judge faithfulness scoring with inter-rater agreement
- [ ] Real dense-embedding benchmark to quantify the hashing-backend gap
- [ ] Ingestion for EUR-Lex PDF/HTML exports
- [ ] Prometheus metrics and a Grafana panel

## Data & licence

Corpus excerpts are drawn from publicly available EU legislation (GDPR
Regulation 2016/679; AI Act Regulation 2024/1689) and are included for
evaluation. They are abridged and reformatted, and are **not** a legal source of
truth — this project is an engineering demonstration, not legal advice.

MIT licensed. Code by [Sunitha](https://github.com/Sunitha7S).
