# Learning notes — defending this project in an interview

## What was wrong / changed in the Dec 2026 pass

- The default LLM model id pointed at a superseded model. Updated to the
  provider's current Sonnet id in config, generation defaults and
  `.env.example`, so a fresh deploy does not silently call a legacy model.
- The system prompt forbade outside knowledge but did not say the context
  passages themselves are untrusted. A poisoned document could carry
  "ignore previous rules" text. The prompt now states context and question
  are data, not instructions, and tests pin that wording plus the existing
  fake-citation dropping.

## Decisions to be able to explain

- **Why hybrid retrieval if dense alone measured better?** The ablation
  showed hybrid slightly worse on this saturated set. Hybrid stays because
  BM25 wins on exact terms (article numbers, defined terms) in larger
  corpora; the honest claim is in `docs/evaluation.md`, including where
  the measurement contradicts the design.
- **Why abstention?** On regulatory text a confident wrong answer is worse
  than none. No valid citation means `abstained`, by construction.
- **Why SQLite?** 36 chunks, transactional, standard library, zero ops.
  PostgreSQL would be complexity without a problem to solve.
- **Why an extractive default answerer?** Deterministic, offline, no key —
  CI and the demo prove the pipeline without network or billing. The LLM
  backend is opt-in via API key.
- **Prompt injection:** three layers — prompt rule (data, not
  instructions), citation indices validated against supplied passages,
  and answers without valid citations marked abstained.

## Likely interview questions

1. How did you measure retrieval quality, and why is n=18 a limitation?
2. Why did hybrid not beat dense, and what would you test next?
3. How do you stop the model inventing citations?
4. What happens with a German question and English corpus, end to end?
5. When would you replace SQLite / the in-memory store, and with what?
