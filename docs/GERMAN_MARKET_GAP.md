# German market gap check — Werkstudent and junior LLM/AI roles

Checked December 2026 against what Berlin Werkstudent and junior AI/LLM
postings repeatedly ask for: Python, REST APIs (FastAPI), Docker, Git/CI,
testing, SQL, retrieval/LLM evaluation, and clear English documentation.
German-language product surface is a plus, not a requirement, for most
engineering roles.

| Requirement | This project | Status |
|---|---|---|
| Python + typing + lint | Python 3.11/3.12, ruff in CI | Covered |
| FastAPI / REST | `/query`, health/readiness, rate limiting | Covered |
| Docker | Multi-stage non-root image, compose, Render/Fly config | Covered (image not rebuilt in the Dec 2026 check — no local Docker) |
| Tests + CI | 104 tests verified passing locally 31 Dec 2026, GitHub Actions on 3.11/3.12, eval regression gate | Covered |
| SQL | SQLite chunk store (`docstore.py`), transactional, stdlib only | Covered at small scale; PostgreSQL not justified for a 36-chunk corpus |
| Retrieval | BM25 + dense hybrid (RRF), multilingual embeddings | Covered |
| LLM evaluation | 20-question bilingual golden set, ablation, paired bootstrap, abstention + citation grounding scored | Covered, but the set has saturated (recall 1.000) — it can no longer rank variants |
| Prompt-injection defence | System prompt treats context/question as untrusted data; fake citation indices dropped and tested | Added Dec 2026 |
| Live demo | Render demo returned HTTP 200 on 31 Dec 2026 | Covered (free tier sleeps) |
| Model config | Default updated to the provider's current Sonnet model id | Updated Dec 2026 |

## Remaining gaps, honestly

1. **Golden set is small and saturated** (n=18 answerable). A larger,
   harder set with near-duplicate articles is the next evaluation step;
   until then, variant rankings beyond "dense beats BM25 cross-lingually"
   are not claimed.
2. **End-to-end German answerability is not measured.** Retrieval of German
   questions is measured; answering in German needs the LLM backend and is
   not in the harness yet.
3. **No PostgreSQL / cloud deployment evidence in this repo.** Deliberate:
   SQLite fits the corpus size. SQL evidence at larger scale belongs in a
   data project, not forced in here.
4. **Screenshot in the README is still a placeholder comment.** The live
   demo link carries the proof until a capture is added.
