# Demo assets — what to record

A reviewer spends 60 seconds. The GIF is what they actually watch, so it must
prove the three claims the README makes, in order, without narration.

## 1. Demo GIF (the priority asset)

**Target:** ≤ 20 s, ≤ 4 MB, 1280×720, ~12 fps, loops cleanly.
**Place:** directly under the title in the README, above everything else.
**Tool:** [ScreenToGif](https://www.screentogif.com/) on Windows.

Record a terminal split beside a browser at `/docs`, and capture exactly this
sequence — nothing else, no typing hesitation, no file browsing:

| # | Seconds | Action | What it proves |
|---|---|---|---|
| 1 | 0–4 | `POST /query` with the **German** question `"Was sind die Meldefristen bei einer Datenpanne?"` → answer returns with `Art. 33(1)` citation | cross-lingual retrieval, the headline claim |
| 2 | 4–8 | Expand the response to show `citations[]` and `latency_ms` | answers are auditable, not vibes |
| 3 | 8–12 | `POST /query` asking something the corpus cannot answer → `abstained: true` | it refuses instead of hallucinating — the rarest thing to show |
| 4 | 12–16 | Rapid-fire the endpoint until `429` with `Retry-After` | production limits are real, not documented-only |
| 5 | 16–20 | `make ablation-dense` scrolling to the results table | the benchmark is reproducible in one command |

Beat 3 is the one most candidates cannot show. Do not cut it for time — cut
beat 5 instead.

**Pre-flight:** clear the terminal, use a light-on-dark theme at ≥ 16 pt, set
`RATE_LIMIT_BURST=3` so beat 4 triggers quickly, and pre-warm the model so no
download appears mid-recording.

## 2. Screenshots

| File | Content | Used in |
|---|---|---|
| `docs/images/swagger.png` | `/docs` showing all six endpoints | README API section |
| `docs/images/health.png` | `/health` JSON with `embedder.semantic: true` and secrets shown as `"set"` | README production section |
| `docs/images/ci.png` | green Actions run with all three jobs | README badge area |

The `/health` shot matters more than it looks: it shows redaction working and
the embedder self-reporting whether it is semantic.

## 3. Benchmark visuals

Already generated and committed — no recording needed:

```bash
python -m eval.plot_results eval/results_local_dense.json docs/images/retrieval-benchmark.svg
```

Regenerate whenever the ablation is re-run. SVG stays crisp at any zoom and
needs no plotting dependency.

## What NOT to record

- Code scrolling — reviewers read code on GitHub, not in a GIF
- `pip install` or model downloads — dead time
- The IDE, file tree, or anything with a personal path or key visible
- Anything longer than 20 s; a GIF that outlasts attention is worse than none
