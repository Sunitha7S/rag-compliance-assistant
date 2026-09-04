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

`/` serves a self-contained demo page that calls `/query` from the browser. It
is package data (`src/rag_compliance/static/index.html`), read once at startup —
no build step, no CDN, no external subresource, which keeps it working behind a
strict CSP. It is declared in `[tool.setuptools.package-data]`; without that
entry the image builds green and then 500s on `/`, so the Docker CI job asserts
the root path returns HTML.

## Choosing the platform

Verified September 2026, for the constraint "completely free, no payment method".

| Platform | Free for this app? | Why |
|---|---|---|
| **Render** | **Yes — chosen** | Free web-service plan (0.1 CPU / 512 MB), Docker runtime, blueprint-as-code, Frankfurt region, no card required. |
| Hugging Face Spaces | No | Only *Static* Spaces are free. Gradio and Docker Spaces "require a paid plan to create" (PRO for personal accounts). |
| Railway | No | The free plan is a 30-day $5 trial, then $1/month. Also caps at 0.5 GB RAM per service. |
| Fly.io | No | "All organizations require a credit card on file." Usage is billed per second with no free allowance. |
| Koyeb | No | The free web-service tier was withdrawn; the entry paid plan starts at $10 of included usage. |
| Google Cloud Run | No | Generous always-free quota, but a billing account with a card is mandatory to enable the API. |
| Vercel / Netlify | No | No long-lived ASGI process; the startup-ingest model does not fit serverless invocations. |

Render's costs are its 15-minute idle spin-down and its lack of a persistent
disk — both documented below, and neither one changes the code.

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

Render spins a free web service down after **15 minutes without inbound
traffic**, and spinning back up "takes about one minute" — not the few seconds an
earlier version of this file claimed. The demo page says so in the browser rather
than looking hung. `healthCheckPath` is `/ready` rather than `/health`, so Render
only routes traffic once the index is populated.

A workspace also gets 750 free instance-hours per calendar month. A single
service that sleeps when idle cannot exhaust them; two always-on ones would.

### Memory

The free instance has 512 MB. `EMBEDDING_PROVIDER` is pinned to `hashing`
because the local sentence-transformers model needs roughly 700 MB and would be
OOM-killed. Retrieval on the live demo is therefore **lexical, not semantic** —
the published benchmark numbers come from a local run with the real model, and
the README says so.

## Platform notes

**Any host with volumes (Fly.io, paid Render, Railway)** — mount a volume at
`/app/state` and point `DB_PATH` at it to make `/ingest` durable. Set
`EMBEDDING_PROVIDER`, `EMBEDDING_STRICT=true`, and the API keys as secrets.
Memory: ~250 MB with `hashing`, ~700 MB with `local` on CPU. [`fly.toml`](../fly.toml)
is a working config for this; it is kept because it is the shape a durable
deployment takes, not because Fly is free — Fly requires a card.

**Behind a proxy** — see *Who the rate limiter thinks you are* below.

## Response headers

Every response carries `X-Content-Type-Options: nosniff`,
`X-Frame-Options: DENY` and `Referrer-Policy: no-referrer`, applied by the
outermost middleware so a 413 or a 429 is covered as well as a 200.

The Content-Security-Policy is chosen by content type, not by route:

| Response | Policy |
|---|---|
| JSON | `default-src 'none'` — it can load, frame and reach nothing |
| The demo page | `default-src 'none'` plus a SHA-256 hash of each of its own inline `<style>` and `<script>` blocks, and `connect-src 'self'` for its call to `/query` |

Hashing the inline blocks is what lets the page stay a single self-contained
file without `'unsafe-inline'`, which would permit every injected script as well
as the intended one. The hashes are computed from the page at startup rather
than written into a constant, so editing the markup cannot leave a stale hash
that breaks the demo in production while the tests still pass — and a test
asserts the served header equals a freshly computed policy.

**`/docs` and `/redoc` are exempt from CSP only.** Swagger UI is third-party and
loads its assets from a CDN, so it cannot run under either policy. The choice was
to weaken the policy for every response or to exempt two documentation routes;
this does the latter, and they still receive the other three headers.

## Who the rate limiter thinks you are

With no proxy, the peer address is the caller and `TRUSTED_PROXY_HOPS=0` (the
default) is correct. Behind a load balancer the peer address is the *balancer*,
so every visitor shares one bucket: the limit still protects the instance and
the metered API behind it, but it is no longer per-client.

`X-Forwarded-For` is a list that each hop **appends** to. Entries on the left are
what the caller sent; entries on the right are what proxies actually observed:

```
X-Forwarded-For: <anything the caller typed>, <what proxy 1 saw>, <what proxy 2 saw>
                  \___ attacker-controlled ___/ \______ trustworthy _______________/
```

So the key is counted from the right. `TRUSTED_PROXY_HOPS=1` uses the last entry,
`=2` the second-to-last, and so on. **Setting it higher than the real chain is
the dangerous direction** — it reaches into the part of the list the caller
wrote, and anyone can then mint a fresh bucket per request. Reading the *leftmost*
entry, the obvious implementation, is that bug by default.

### Measuring the hop count before setting it

Do not guess it from a vendor's marketing page. On the platform in question:

```bash
curl -s $HOST/health -H 'x-forwarded-for: PROBE'    # a value you can recognise
```

then read the access log for the arriving header. The number of entries **after**
`PROBE` is the real hop count. Repeat from a second network before trusting it —
some platforms route through a different number of layers per region.

**On this deployment it stays 0.** Render does not document its forwarding chain
depth on any of its networking pages, and a burst test against the live service
returned more successes than a single bucket allows, which is consistent with
several balancer addresses. Rather than guess a number whose failure mode is a
silently bypassable limit, the header is ignored and the README says plainly that
the limit is per source rather than per client.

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
