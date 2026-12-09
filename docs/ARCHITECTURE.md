# Architecture

The engine separates **retrieval** (what evidence the caller may see and how it ranks) from
**reasoning** (whether to answer, what to say, and whether the answer holds up). Each side
has its own metrics and its own trace spans. A wrong answer can then be pinned on retrieval
(the right passage never reached the top 5) or on reasoning (it did, and the gate,
generator or verifier mishandled it).

## Pipeline

```mermaid
flowchart LR
    Q[Question + Principal<br/>from API key] --> R

    subgraph R[Retrieval: rag.retrieval]
        direction TB
        L[Lexical search<br/>BM25 / ts_rank_cd] --> F
        D[Dense search<br/>bge-small / pgvector] --> F
        F[RRF fusion k=60<br/>x deprecated 0.5<br/>x recency]
    end

    subgraph K[Rerank and gate: rag.rerank]
        direction TB
        RR[Conservative rerank<br/>coverage + cosine<br/>identifier and status penalties] --> G1{score >= calibrated<br/>threshold?}
        G1 -- no --> A1[ABSTAINED<br/>low_evidence]
        G1 -- yes --> G2{varies_by value<br/>missing?}
        G2 -- yes --> A2[ABSTAINED<br/>missing_parameter]
        G2 -- no --> G3{unresolved<br/>conflict?}
        G3 -- yes --> A3[ABSTAINED<br/>conflict]
    end

    subgraph V[Reasoning: rag.generation + rag.verification]
        direction TB
        CTX[Context: passing chunks<br/>deprecated dropped if active exists] --> GEN[Generator<br/>mock or LiteLLM<br/>cites doc_id:chunk_id]
        GEN --> VER[Claim verifier<br/>citations, numbers, IDs, overlap]
        VER -->|some claims supported| OK[ANSWERED<br/>unsupported claims removed]
        VER -->|none supported| A4[ABSTAINED<br/>unsupported]
    end

    R --> RR
    G3 -- no --> CTX
```

The ACL predicate (`tenant_id` plus role overlap) sits inside both search queries in
`R`. Nothing outside the caller's scope is scored, fused, reranked or shown to the
generator (ADR 0001).

## Request sequence and trace

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI /v1/query
    participant E as Engine (rag.query span)
    participant S as Store (SQLite or Postgres+pgvector)
    participant M as Generator (mock / LiteLLM)

    C->>API: Bearer key + {"question": ...}
    API->>API: key -> Principal (tenant, roles); body cannot carry either
    API->>E: answer(question, principal)
    E->>S: lexical_search(principal, q, 20)  [WHERE tenant AND roles]
    E->>S: vector_search(principal, v, 20)   [WHERE tenant AND roles]
    Note over E: retrieval_ms
    E->>E: RRF + version weights -> rerank -> gate
    Note over E: rerank_ms
    alt gate abstains
        E-->>API: ABSTAINED + clarifying questions
    else gate passes
        E->>M: question + cited context (marked untrusted)
        Note over E: generation_ms, tokens, cost
        E->>E: verify claims, drop unsupported
        Note over E: verification_ms
        E-->>API: ANSWERED + citations, conflicts, warnings
    end
    API-->>C: QAResponse (status, answer, citations, timings_ms, usage)
```

Every request emits one `rag.query` root span with child spans `rag.retrieval`
(RETRIEVER), `rag.rerank` (RERANKER), `rag.generation` (LLM) and `rag.verification`
(GUARDRAIL), using OpenInference span kinds so Arize Phoenix renders them. The root span
also carries `retrieval_ms`, `rerank_ms`, `generation_ms`, `verification_ms`,
`llm.token_count.prompt`, `llm.token_count.completion`, `llm.cost_usd` and `rag.status`.

## Diagnosing a bad answer

| Symptom in the trace / eval row | Likely layer | Where to look |
|---|---|---|
| Relevant doc absent from `retrieval.documents` | Retrieval | Embedder, lexical query, chunking (`ingestion/chunker.py`) |
| Relevant doc present but not top-ranked after rerank | Rerank | `retrieval/rerank.py` weights, identifier penalty |
| `ABSTAINED low_evidence` with the right passage in the top 5 | Gate calibration | `make calibrate`, `ABSTAIN_THRESHOLD` |
| `ABSTAINED conflict` you think is wrong | Conflict detection | `retrieval/conflicts.py`, the document's `varies_by` |
| Answer cites the right chunk but says something else | Generation | prompt (`generation/prompts.py`), model |
| `verification.unsupported_claims` non-empty | Verification caught it | generator output; the claims were removed |

## Components

| Module | Responsibility |
|---|---|
| `ingestion/loaders.py` | Markdown (YAML front matter), HTML (`<meta>`), JSON (`meta` + records); rejects docs without tenant, roles or status |
| `ingestion/chunker.py` | Heading-path-preserving chunks, positional IDs `c0..cn`, document hash over metadata + chunks |
| `ingestion/pipeline.py` | Idempotent incremental indexing: skip unchanged, replace changed |
| `retrieval/store.py` | Store contract and `require_principal` (fail closed) |
| `retrieval/sqlite_store.py` | Offline backend; ACL in SQL, BM25 and cosine over authorized rows |
| `retrieval/pg_store.py` | Postgres backend; `tsvector` GIN, HNSW on `vector(384)`, roles GIN, iterative scans |
| `retrieval/embedders.py` | `HashingEmbedder` (CI) and `FastEmbedEmbedder` (bge-small); ingestion and engine start-up both refuse an index built by a different embedder |
| `retrieval/fusion.py`, `rerank.py`, `conflicts.py` | RRF + version weights, conservative rerank, quantity conflicts |
| `generation/gate.py` | Ordered abstention gate and clarifying questions |
| `generation/generators.py`, `prompts.py` | Extractive mock and LiteLLM generators; citation-first prompt |
| `generation/verifier.py` | Claim-level citation, number, identifier, link, negation and overlap checks |
| `engine.py` | Modes `dense`, `hybrid` and `full`; tracing; response assembly |
| `api/app.py` | Bearer key → principal; strict request model |
| `evaluation/` | Golden-set runner, metrics, ACL oracle, calibration sweep, CI gates |

## Data model (Postgres)

```mermaid
erDiagram
    documents ||--o{ chunks : contains
    documents {
        text tenant_id PK
        text doc_id PK
        text doc_hash
        jsonb meta
    }
    chunks {
        text tenant_id PK
        text doc_id PK
        text chunk_id PK
        text_array allowed_roles "GIN, cardinality > 0"
        text_array heading_path
        text text
        text search_text
        tsvector tsv "generated, GIN"
        vector_384 embedding "HNSW cosine"
    }
```

## What the offline mode does and does not prove

- `EMBEDDER=mock` is a feature-hashing embedder: deterministic, with no download and
  surface similarity only. It keeps CI fast and reproducible, and it is not the source of
  the README's headline numbers.
- `LLM_PROVIDER=mock` is an extractive reader: it quotes the best passage with citations
  and always answers when given context. It never invents facts, so faithfulness near
  100% is expected. The live pass (`LLM_PROVIDER=anthropic`) is where the verifier earns
  its keep.
- The verifier is lexical and numeric, not an entailment model. It catches fabricated
  citations, invented numbers and off-topic sentences, not subtle paraphrase errors.
