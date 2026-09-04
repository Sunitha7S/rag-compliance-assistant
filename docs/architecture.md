# Architecture

Four views: components, request flow, the retrieval pipeline, and how the
evaluation harness gates changes.

## 1. Components

Which pieces exist, what is pluggable, and — the point of the diagram — which
things are a **source of truth** versus a **derived index**.

```mermaid
graph TB
    Client["HTTP client"]

    subgraph API["FastAPI surface"]
        MW["Middleware<br/>headers → size limit → rate limit → request id"]
        EP["/ (demo page) · /query · /ingest<br/>/documents · /health · /ready"]
    end

    subgraph Core["Retrieval core — standard library only"]
        CH["Chunker<br/>article/paragraph aware"]
        RET["HybridRetriever<br/>RRF fusion"]
        GEN["Answerer<br/>cites or abstains"]
    end

    subgraph Truth["Source of truth"]
        DS[("SQLite<br/>document store")]
    end

    subgraph Derived["Derived indexes — rebuilt at startup"]
        BM["BM25 index<br/>in-process"]
        VS[("Vector store<br/>in-memory or Qdrant")]
    end

    subgraph Providers["Embedding providers"]
        L["local<br/>sentence-transformers"]
        A["api<br/>OpenAI-compatible"]
        H["hashing<br/>no dependencies"]
    end

    Client --> MW --> EP
    EP --> CH --> DS
    DS -.->|rebuild| BM
    DS -.->|rebuild| VS
    EP --> RET
    RET --> BM
    RET --> VS
    RET -->|resolve chunk| DS
    RET --> GEN
    GEN --> EP
    RET -.-> Providers

    classDef truth fill:#1f6f3f,stroke:#0d3b21,color:#fff
    classDef derived fill:#7a4d00,stroke:#432a00,color:#fff
    class DS truth
    class BM,VS derived
```

Vectors hold **ids only**. Every hit is resolved against the document store, so
a vector whose chunk was deleted is skipped rather than surfacing as an empty
citation.

## 2. Request flow

Where a request can be rejected, and where it can end in an abstention.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant S as Size limiter
    participant R as Rate limiter
    participant Q as /query
    participant H as Retriever
    participant D as Document store
    participant G as Answerer

    C->>S: POST /query
    alt body > MAX_REQUEST_BYTES
        S-->>C: 413 too large
    else within limit
        S->>R: forward
        alt bucket empty
            R-->>C: 429 + Retry-After
        else token available
            R->>Q: forward
            Q->>H: retrieve(question)
            par lexical
                H->>H: BM25 top-20
            and semantic
                H->>H: embed + vector top-20
            end
            H->>H: reciprocal rank fusion
            H->>D: resolve chunk ids
            D-->>H: chunks
            H-->>Q: top-5 scored chunks
            Q->>G: answer(question, contexts)
            alt no supporting passage
                G-->>C: 200 abstained=true, no citations
            else supported
                G-->>C: 200 answer + citations + request_id
            end
        end
    end
```

## 3. Retrieval pipeline

Why fusion is on rank rather than score, and where the measured weakness is.

```mermaid
flowchart LR
    Q["Question<br/>DE or EN"] --> T["tokenize"]
    Q --> E["embed"]

    T --> B["BM25<br/>unbounded scores"]
    E --> V["cosine<br/>bounded −1..1"]

    B --> BR["ranked ids"]
    V --> VR["ranked ids"]

    BR --> F["RRF<br/>Σ 1/(k + rank)"]
    VR --> F

    F --> TK["top-k"]
    TK --> RS["resolve against<br/>document store"]
    RS --> OUT["ScoredChunk<br/>+ per-retriever components"]

    B -.->|"DE hit-rate 0.25"| WARN>"lexical fails<br/>cross-lingually"]
    V -.->|"DE hit-rate 1.00"| OK>"semantic holds"]

    style WARN fill:#7a1f1f,stroke:#4a0f0f,color:#fff
    style OK fill:#1f6f3f,stroke:#0d3b21,color:#fff
```

Score magnitudes are never mixed. BM25 is unbounded and corpus-dependent while
cosine is bounded, so a weighted sum needs per-corpus retuning and breaks
silently when either distribution shifts. RRF fuses on rank and needs no tuning;
the cost is losing score margin, which is why each result still carries its
per-retriever components.

## 4. Evaluation workflow

How a retrieval change is accepted or rejected.

```mermaid
flowchart TD
    START["change to retrieval"] --> RUN["python -m eval.run_eval"]
    RUN --> ING["ingest corpus into<br/>an in-memory store"]
    ING --> LOOP["run 20 golden queries<br/>18 answerable · 2 not"]

    LOOP --> M1["retrieval metrics<br/>recall · precision · MRR · nDCG"]
    LOOP --> M2["citation grounding<br/>do citations point at retrieved text?"]
    LOOP --> M3["abstention rate<br/>on the unanswerable pair"]

    M1 --> GATE{"within tolerance<br/>of eval/baseline.json?"}
    M2 --> GATE
    M3 --> GATE

    GATE -->|no| FAIL["exit 1 — CI fails"]
    GATE -->|yes| PB["paired bootstrap<br/>vs the alternative retriever"]

    PB --> SIG{"CI excludes zero?"}
    SIG -->|no| NOCLAIM["no improvement may be claimed<br/>even if the mean rose"]
    SIG -->|yes| CLAIM["improvement is defensible"]

    style FAIL fill:#7a1f1f,stroke:#4a0f0f,color:#fff
    style NOCLAIM fill:#7a4d00,stroke:#432a00,color:#fff
    style CLAIM fill:#1f6f3f,stroke:#0d3b21,color:#fff
```

The `NOCLAIM` branch is not decoration — it is the path this project actually
took. Hybrid retrieval showed a higher mean than dense-only on the hashing
backend, the paired bootstrap returned an interval containing zero, and the
claim was withdrawn from the README. See [evaluation.md](evaluation.md).
