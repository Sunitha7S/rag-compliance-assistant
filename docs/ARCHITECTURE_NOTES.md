# Architecture notes

Notes on a few design choices, mainly so future-me remembers the reasoning.

## Prompt injection

The system prompt already forbade outside knowledge, but it did not say
that the retrieved passages themselves are untrusted. A poisoned document
could carry "ignore previous rules" text inside a chunk. The prompt now
states that context and question are data, not instructions. Tests pin
that wording, along with the existing behaviour of dropping citations
that do not resolve to a supplied passage.

## Why hybrid retrieval

Dense retrieval measured slightly better than hybrid on the current
golden set, which is small and close to saturated. Hybrid stays because
BM25 is stronger on exact terms — article numbers and defined terms —
once the corpus grows beyond two documents. The evaluation write-up in
`docs/evaluation.md` records where the measurement contradicts the
design rather than smoothing it over.

## Why abstention

On regulatory text a confident wrong answer is worse than no answer.
An answer without a valid citation is marked `abstained` by construction,
not by a post-hoc check.

## Why SQLite

The corpus is 36 chunks. SQLite is transactional, in the standard
library, and needs no separate service. PostgreSQL would be complexity
without a problem to solve at this size. The vector index is derived
from the document store and rebuilt at startup, so there is one source
of truth.

## Why an extractive default answerer

The default answerer is deterministic, works offline, and needs no API
key, so CI and the demo exercise the full pipeline without network or
billing. The LLM backend is opt-in via API key.
