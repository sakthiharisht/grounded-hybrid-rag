# grounded-hybrid-rag

**A self-auditing hybrid retrieval and grounded Q&A engine for messy, versioned, multi-tenant
business documentation.** It answers with span-level citations, refuses to guess, and ships the
benchmark that proves both.

Typical RAG demos fail in production for four reasons. This repo fixes each one and measures it:

| Production failure | What this engine does | Proven by |
|---|---|---|
| Vector search misses exact IDs, error codes and acronyms | Lexical + dense retrieval fused with RRF, then a reranker that penalises passages missing an exact identifier from the query | `exact_id` questions: 87.5% → 100% |
| Deprecated or conflicting docs produce wrong answers | Version-aware weighting, deprecated chunks dropped from context when an active source exists, cross-document conflict detection that abstains instead of picking a side | `deprecated_trap` 50% → 83%, `conflict` 0% → 100% |
| Tenant or role permissions leak when filtered after retrieval | Tenant and role predicates inside the SQL that selects candidates, before ranking; fails closed; one contract suite runs against SQLite and Postgres | ACL leakage rate 0.0% in every mode; CI fails above 0 |
| The LLM answers confidently without evidence | Calibrated abstention gate (low evidence, missing parameter, unresolved conflict) plus a post-generation claim verifier that strips unsupported sentences | Abstention recall 13% → 100%; `unanswerable` 0% → 100% |

## Benchmark

`EMBEDDER=fastembed make eval`: 40 golden questions over a 46-document, two-tenant corpus.
Real local embeddings (`BAAI/bge-small-en-v1.5`), deterministic extractive generator (no LLM),
SQLite backend, abstention threshold calibrated on a separate question set.

| Stage | Metric | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---|---:|---:|---:|
| Retrieval | Recall@5 | 1.000 | 1.000 | 1.000 |
| Retrieval | MRR | 0.919 | 0.882 | **0.984** |
| Retrieval | nDCG@5 | 0.942 | 0.912 | **0.988** |
| Retrieval | ACL leakage rate | 0.0% | 0.0% | 0.0% |
| End-to-end | Answer accuracy | 57.5% | 62.5% | **97.5%** |
| End-to-end | Grounded faithfulness | 100.0% | 100.0% | 100.0% |
| End-to-end | Citation accuracy | 83.9% | 90.3% | **100.0%** |
| End-to-end | Abstention precision | 100.0% | 100.0% | 93.8% |
| End-to-end | Abstention recall | 13.3% | 13.3% | **100.0%** |
| End-to-end | p95 latency (ms) | 7.4 | 10.9 | 10.2 |
| End-to-end | Cost / query (USD) | $0.0000 | $0.0000 | $0.0000 |
| End-to-end | Tokens / query | 372 | 380 | 142 |

| Question category | n | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---:|---:|---:|---:|
| exact_id | 8 | 87.5% | 87.5% | 100.0% |
| semantic | 9 | 100.0% | 100.0% | 100.0% |
| deprecated_trap | 6 | 50.0% | 83.3% | 83.3% |
| acl_trap | 6 | 66.7% | 66.7% | 100.0% |
| conflict | 3 | 0.0% | 0.0% | 100.0% |
| missing_parameter | 3 | 0.0% | 0.0% | 100.0% |
| unanswerable | 5 | 0.0% | 0.0% | 100.0% |

Raw output, including every question's answer, ranking and timing:
[`evals/results/fastembed-mock-sqlite.md`](evals/results/fastembed-mock-sqlite.md) and its `.json`.
The CI run uses the zero-download hashing embedder instead
([`mock-mock-sqlite.md`](evals/results/mock-mock-sqlite.md): 60.0% / 67.5% / 100.0% answer accuracy).
The same benchmark on **Postgres + pgvector** (`ghr eval --store postgres`) gives identical end-to-end
results; only Hybrid RRF's MRR differs (0.844, since `ts_rank_cd` is not BM25)
([`fastembed-mock-postgres.md`](evals/results/fastembed-mock-postgres.md)).

**What the numbers mean, and what they don't:**

- **Provenance.** Retrieval columns come from local bge-small embeddings. End-to-end columns use
  the deterministic extractive generator, so cost is $0 and faithfulness is near 100% by
  construction: it only quotes. The same lexical verifier that filters answers also grades them.
  See the live Claude pass below for real generation.
- **Small corpus.** Recall@5 saturates at 1.0: with 46 documents, the right document is almost
  always somewhere in the top 5. MRR, nDCG and end-to-end accuracy carry the comparison.
- **RRF alone is not a win.** Hybrid RRF ranks slightly *worse* than dense here (MRR 0.882 vs
  0.919), because BM25 surfaces passing mentions such as changelog lines. The reranker recovers
  ranking (0.984). RRF's value shows up downstream (deprecated traps 50% → 83%).
- **One honest miss.** The full pipeline abstains on "How long is the grace period before a
  deleted account is permanently removed?". The lexical half of the reranker does not match
  *deleted/removed* to *deletion/permanent*, and the calibrated threshold prefers abstaining
  over guessing.
- **Built together.** The corpus, golden set and engine were written in the same project.
  Treat 97.5% as evidence that the design handles these failure modes, not as an accuracy
  estimate for your documents. Calibrate thresholds on your own labelled questions.

### Live LLM pass (Claude Sonnet 5.5)

`EMBEDDER=fastembed LLM_PROVIDER=anthropic make eval`: same 40 questions, same retrieval, real
generation through LiteLLM (`anthropic/claude-sonnet-5-5`), cost priced by LiteLLM.

| Metric | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---:|---:|---:|
| Answer accuracy | 85.0% | 85.0% | **97.5%** |
| Grounded faithfulness | 95.7% | 94.1% | **100.0%** |
| Citation accuracy | 93.5% | **96.8%** | 89.6% |
| Abstention precision | 100.0% | 100.0% | 93.8% |
| Abstention recall | 60.0% | 60.0% | **100.0%** |
| p95 latency (ms) | 1819 | 2278 | **1412** |
| Cost / query (USD) | $0.0021 | $0.0021 | **$0.0008** |

| Question category | n | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---:|---:|---:|---:|
| exact_id | 8 | 100.0% | 100.0% | 100.0% |
| semantic | 9 | 100.0% | 100.0% | 100.0% |
| deprecated_trap | 6 | 100.0% | 100.0% | 83.3% |
| acl_trap | 6 | 100.0% | 100.0% | 100.0% |
| conflict | 3 | 0.0% | 0.0% | 100.0% |
| missing_parameter | 3 | 0.0% | 0.0% | 100.0% |
| unanswerable | 5 | 100.0% | 100.0% | 100.0% |

Full output: [`evals/results/fastembed-anthropic-sqlite.md`](evals/results/fastembed-anthropic-sqlite.md)
and its `.json`.

**What the live run shows:**

- **A strong model closes much of the gap.** Given the same status-tagged, cited context, Claude
  avoids deprecated values and declines unanswerable questions on its own (85% for the baselines).
- **The pipeline still wins where determinism matters.** Conflicts and missing parameters come back
  as structured `ABSTAINED` responses with clarifying questions, where the model alone listed every
  value. Every delivered claim is grounded (100% vs 94-96%). Abstaining before generation, with
  fewer passages, cuts cost per query by about 61% and p95 latency by 22-38% against the baselines.
- **The verifier now handles paraphrase.** An earlier live run lost two answers to an over-strict
  verifier:
  - "...so a refund of $800 requires Finance approval" was blocked because 800 came from the question.
  - A Retry-After instruction was cited once at the end of its two sentences, and the uncited first
    sentence was dropped, leaving a fragment.

  Numbers and identifiers from the question are now accepted, but a question value that contradicts
  the passage ("90 days" against "30 days") is still blocked unless the passage's own value is
  stated too. An uncited sentence inherits the next citation and must still pass every evidence
  check. The one remaining miss is the gate's known *deleted/deletion* paraphrase.
- **Citation accuracy is lower for the full pipeline** (89.6%): in 5 exact-ID answers Claude also
  cites the API changelog line that mentions the same error code, which the golden set does not
  count as relevant. The live run is not a CI gate.

Reproduce with your own key: `make setup`, set `ANTHROPIC_API_KEY`, then the command above.

## Architecture

```mermaid
flowchart LR
    U[Client] -->|Bearer API key| API[FastAPI]
    API -->|Principal from key| RET

    subgraph RET[Retrieval]
        LEX[Lexical<br/>BM25 / tsvector] --> RRF[RRF + version weights]
        DEN[Dense<br/>bge-small / pgvector] --> RRF
    end

    DB[(Postgres + pgvector<br/>or SQLite)] -.->|WHERE tenant AND roles<br/>before ranking| LEX
    DB -.-> DEN

    RRF --> RR[Conservative rerank]
    RR --> GATE{Abstention gate<br/>evidence / parameter / conflict}
    GATE -->|abstain| AB[ABSTAINED +<br/>clarifying questions]
    GATE -->|pass| GEN[Generator<br/>mock or LiteLLM]
    GEN --> VER[Claim verifier]
    VER --> ANS[ANSWERED with<br/>doc_id:chunk_id citations]

    RET -. spans .-> OTEL[OpenTelemetry -> Phoenix]
    GEN -. spans .-> OTEL
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the retrieval-vs-reasoning split, request
sequence, trace layout and a triage table. The design decisions are in three ADRs:
[SQL-layer ACLs](docs/adr/0001-sql-layer-acl-enforcement.md),
[hybrid RRF + reranking](docs/adr/0002-hybrid-rrf-and-reranking.md),
[calibrated abstention](docs/adr/0003-calibrated-abstention-thresholds.md).

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Docker is optional.

```bash
uv sync                    # core + dev tools; no model downloads
make demo                  # ingest the sample corpus in memory, run 7 showcase questions
make test                  # unit + contract tests (Postgres cases skip without a database)
make eval                  # offline benchmark + regression gates (what CI runs)
```

With real local embeddings:

```bash
make setup                                    # adds fastembed (~130 MB model on first use) and litellm
EMBEDDER=fastembed make calibrate eval
```

Full stack (Postgres + pgvector, Arize Phoenix, API):

```bash
cp .env.example .env       # fill in POSTGRES_PASSWORD and GHR_API_KEYS; compose refuses to start without them
make up                    # API on 127.0.0.1:8000, Phoenix UI on 127.0.0.1:6006
curl -s http://127.0.0.1:8000/v1/query \
  -H "Authorization: Bearer <a key from GHR_API_KEYS>" \
  -H "Content-Type: application/json" \
  -d '{"question": "What does error BIL-4012 mean?"}'
make test-pg               # ACL contract suite against a separate ghr_test database (never the app's)
```

Example response (abridged):

```json
{
  "status": "ABSTAINED",
  "abstain_reason": "conflict",
  "clarifying_questions": [
    "Sources disagree: [pricing-2026:c0] (active, effective 2026-01-01) says $49; [memo-pro-price-increase:c0] (active, effective 2026-09-15) says $59. Which one applies to your case, or should the document owners confirm?"
  ],
  "timings_ms": {"retrieval_ms": 2.7, "rerank_ms": 0.8}
}
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDER` | `mock` | `mock` (hashing, CI) or `fastembed` (`BAAI/bge-small-en-v1.5`, local CPU) |
| `LLM_PROVIDER` | `mock` | `mock`, `anthropic`, `openai` or `litellm` |
| `LLM_MODEL` | `anthropic/claude-sonnet-5-5` for `anthropic` | Any LiteLLM model string; required for `openai` and `litellm` |
| `DATABASE_URL` | unset (SQLite at `SQLITE_PATH`) | `postgresql://...` for Postgres + pgvector |
| `ABSTAIN_THRESHOLD` | calibrated per embedder | Override in [0.05, 0.95] |
| `GHR_API_KEYS` | empty (every request is rejected) | JSON `{"<key>": {"tenant_id": "...", "roles": [...]}}`; keys need 32+ chars of `[A-Za-z0-9_-]` (`secrets.token_urlsafe(32)`) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset (no export) | For example `http://phoenix:6006` |

## Documents

Markdown with YAML front matter, HTML with `<meta>` tags, or JSON with a `meta` object, stored as
`<corpus>/<tenant_id>/...`. Ingestion rejects a document whose `tenant_id` disagrees with its folder,
any missing `tenant_id`, empty `allowed_roles` or invalid `status`, and duplicate metadata keys (a
second `allowed_roles:` line never silently wins).

```yaml
---
doc_id: pricing-2026
tenant_id: acme
allowed_roles: [employee]
effective_date: 2026-01-01
status: active            # or deprecated
source_uri: kb://acme/billing/pricing-2026
title: Plans and Pricing 2026
varies_by:                # optional: answers differ per plan, so ask which one
  plan: [Starter, Pro, Enterprise]
---
```

Re-running `ghr ingest` is idempotent: unchanged documents are skipped, and changed ones are
replaced atomically. The corpus directory is the source of truth: documents that disappeared from it,
or moved to another tenant, are deleted from the index (`--keep-missing` opts out). Without that
step, a document re-filed under the right tenant would stay readable under the wrong one.

## Project layout

```
src/grounded_rag/
  ingestion/      loaders, structure-aware chunker, idempotent indexing
  retrieval/      SQLite + Postgres stores (ACL in SQL), embedders, BM25, RRF, rerank, conflicts
  generation/     abstention gate, prompts, mock + LiteLLM generators, claim verifier
  observability/  OpenTelemetry stage spans
  evaluation/     golden-set runner, metrics, ACL oracle, calibration, gates
  engine.py       dense | hybrid | full pipeline
  api/app.py      FastAPI, bearer key -> principal
data/corpus/      46 docs: acme (billing, security, API, support, engineering, people) + globex
evals/            golden.jsonl (40), calibration.jsonl (18), gates.json, results/
docs/             ARCHITECTURE.md, adr/
```

## Security model, in short

- The tenant and roles come from the API key, never from the request body (extra fields get 422).
- Every candidate query filters by tenant and role in SQL before ranking. A missing tenant or
  empty roles raises instead of searching.
- Abstention messages are built from the caller's own words and passages they may see, so they
  never confirm that a restricted document exists.
- Retrieved text is framed to the LLM as untrusted data, and the verifier strips uncited or
  unsupported claims.
- Compose binds every port to `127.0.0.1` and refuses to start without a database password and
  API keys.

Not included yet: Postgres row-level security as a second layer (ADR 0001), key rotation and
hashed key storage, rate limiting, and semantic (NLI) claim verification.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities privately as described in
[SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
