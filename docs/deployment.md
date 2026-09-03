# Deployment

## What must be true before deploying

1. **Mount durable storage.** `DB_PATH` must point at a volume. Without one,
   everything added through `/ingest` is lost when the container is replaced —
   the corpus in the image is re-ingested, but user documents are not.
2. **Decide the embedding provider deliberately.** The default is `hashing`,
   which is lexical and not semantic. Production should run `local` or `api`.
   Set `EMBEDDING_STRICT=true` so a failed model load stops the container
   instead of quietly degrading retrieval to keyword matching.
3. **Keep the limits on.** `RATE_LIMIT_ENABLED` and `MAX_REQUEST_BYTES` default
   to safe values. With `ANTHROPIC_API_KEY` set, the endpoint is in front of a
   metered API — turning them off makes cost unbounded.

## Startup sequence

`rag_compliance.serve` runs in a fixed order:

1. `Settings.validate()` — a misconfiguration logs every error and exits 1
2. `pipeline.restore()` — rebuilds BM25 and the vector store from SQLite
3. corpus ingestion — **only if** storage came back empty

Step 3 is conditional so restarts do not re-embed the corpus. With a real model
that is the difference between a one-second and a one-minute start.

## Health endpoints

| Endpoint | Meaning | Use for |
|---|---|---|
| `/health` | process is up; returns config with secrets redacted | container healthcheck |
| `/ready` | up **and** the index is non-empty (503 otherwise) | load-balancer readiness |

They are deliberately distinct: an instance with an empty index is alive but
would abstain on every question, so it must not receive traffic.

## Docker

```bash
docker build -t rag-compliance-assistant .
docker run -p 8000:8000 -v rag_state:/app/state rag-compliance-assistant
```

### Image variants

The `EXTRAS` build arg controls which optional dependencies ship in the image.

| Build | Size | Use for |
|---|---|---|
| `--build-arg EXTRAS=""` | 68 MB | in-process vector store (Fly.io config) |
| default, `[qdrant]` | 124 MB | the compose stack, or any `QDRANT_URL` deployment |
| `[qdrant,dense]` | ~2 GB | semantic retrieval in-container; pulls torch |

**Setting `QDRANT_URL` on an image built without the extra crashes at startup**
with `ModuleNotFoundError: No module named 'qdrant_client'` — the compose CI job
exists to catch exactly that.

Full stack with Qdrant:

```bash
docker compose up --build
```

The image runs as an unprivileged user (uid 10001), installs from wheels built
in a separate stage so no compiler ships in the runtime layer, and declares
`/app/state` as a volume.

### Using a real model in the container

The image does not bundle model weights. Either bake them in at build time:

```dockerfile
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
```

…or mount a warm Hugging Face cache and set `HF_HOME`. Do not rely on a
first-request download: it makes the first user's latency a model download, and
it fails in an air-gapped deployment.

## Render (the deployed demo)

[`render.yaml`](../render.yaml) is a blueprint, so the deployment is reproducible
from the repository rather than from dashboard clicks.

1. Push the repository to GitHub.
2. Render Dashboard → **New** → **Blueprint** → select the repository → **Apply**.
3. Optional: add `ANTHROPIC_API_KEY` under the service's Environment tab. It is
   declared `sync: false` so the value never enters git.

No payment method is required for the free plan.

### Port binding

Render assigns a port through `$PORT`. The container reads it:

```dockerfile
CMD ["sh", "-c", "exec python -m uvicorn rag_compliance.serve:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

A hardcoded `--port 8000` binds the wrong port and every health check fails —
the single most common reason a working image will not deploy on Render, Railway,
Koyeb or Cloud Run. `exec` keeps uvicorn as PID 1 so it receives `SIGTERM` and
shuts down in about two seconds instead of being force-killed at the end of the
grace period.

### Persistence on the free plan

**The free plan has no persistent disk, so `DB_PATH` is container-local and is
lost whenever the service restarts or wakes from sleep.**

What this does and does not affect:

| | Behaviour on free Render |
|---|---|
| The GDPR / AI Act corpus | **Unaffected.** Baked into the image and re-ingested at startup, so the service always returns fully functional. |
| Documents added via `POST /ingest` | **Lost on restart.** They live only for the current container's lifetime. |
| Answers, citations, evaluation | Unaffected. |

This is a plan limitation, not a design flaw: the document store is the source of
truth and the code path is identical either way. Attaching a disk and pointing
`DB_PATH` at it — on Render's paid plan, or any host with a volume — makes
`/ingest` durable with no code change, which is exactly what the compose stack
demonstrates and what the CI restart probe verifies.

### Cold starts

Free services spin down when idle, so the first request after a period of
inactivity waits for a cold start (a few seconds). `healthCheckPath` is `/ready`
rather than `/health`, so Render only routes traffic once the index is populated.

### Memory

The free instance has 512 MB. `EMBEDDING_PROVIDER` is pinned to `hashing`
because the local sentence-transformers model needs roughly 700 MB and would be
OOM-killed. Retrieval on the live demo is therefore **lexical, not semantic** —
the published benchmark numbers come from a local run with the real model, and
the README says so.

## Platform notes

**Fly.io / Render / Railway** — needs a persistent volume mounted at
`/app/state`. Set `EMBEDDING_PROVIDER`, `EMBEDDING_STRICT=true`, and the API
keys as secrets. Memory: ~250 MB with `hashing`, ~700 MB with `local` on CPU.

**Behind a proxy** — set `trust_forwarded_for=True` on `RateLimitMiddleware`
only when a proxy you control actually sets `X-Forwarded-For`. Otherwise the
header is attacker-controlled and lets anyone mint unlimited identities.

## Scaling

The vector store is per-process when `QDRANT_URL` is unset, so **more than one
replica requires Qdrant**; otherwise each replica answers from its own index
and results depend on which one you reach. SQLite is fine for one writer — for
multi-writer deployments, move the document store to Postgres behind the same
`DocumentStore` protocol.

Endpoints are sync `def`, so FastAPI runs them on a threadpool. That is
adequate for CPU-bound retrieval; with a slow LLM backend, throughput is bound
by the threadpool size and the handlers should become `async` with an async
client.

## Backups

Back up the `DB_PATH` volume. Qdrant can be rebuilt from it at any time by
restarting with an empty collection — vectors are a derived index, not a source
of truth.
