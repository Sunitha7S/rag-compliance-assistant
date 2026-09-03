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
