# grounded-hybrid-rag: design

Status: approved in conversation (2026-12-10). Source requirements: the build brief in the session that created this repo.

## Intent

An open-source reference engine for grounded Q&A over messy, versioned, multi-tenant business docs. It must show, with reproducible numbers, that it avoids four production RAG failures:

1. Dense-only search misses exact IDs, error codes and acronyms.
2. Deprecated or conflicting docs produce wrong answers.
3. Tenant/role permissions leak when filtering happens after retrieval.
4. LLMs answer confidently when evidence is missing.

The audience is a Staff/Principal reviewer. The proof is the README's benchmark table: Dense-Only vs Hybrid RRF vs Hybrid + Rerank + Abstention.

## Goals

- Hybrid retrieval (BM25-style lexical + dense) fused with RRF, demoting deprecated and older docs.
- Tenant + role ACLs enforced in the SQL that selects candidates, before any ranking. Fail closed on a missing tenant or empty roles.
- A conservative reranker, a cross-document conflict detector, an abstention gate (low evidence, missing required parameter, unresolved conflict), and a post-generation claim verifier that blocks unsupported claims.
- Per-stage OpenTelemetry timings (`retrieval_ms`, `rerank_ms`, `generation_ms`, `verification_ms`), tokens and cost, exported over OTLP to Arize Phoenix.
- A messy 40+ doc corpus, a 40-question golden set, separate retrieval and end-to-end metrics, and a CI gate on Recall@5, Abstention Precision and ACL leakage.

## Non-goals

- A UI, document upload API, or user management. Ingestion is a CLI.
- Training or fine-tuning models.
- A general-purpose NLI model for verification; the verifier is lexical and numeric, which is stated in the README.

## Anti-goals (failure even if it "works")

- Any path that ranks or returns another tenant's or role's chunk, even transiently.
- Benchmark numbers that are not reproducible from `make eval`, or that are not labelled with the embedder and generator that produced them.
- Abstention messages that reveal that a restricted document exists.

## Runtime modes (decided)

| Setting | Values | Use |
|---|---|---|
| `EMBEDDER` | `mock` (default): deterministic hashed char n-gram embedder, 384-d | unit tests, CI, zero downloads |
| | `fastembed`: `BAAI/bge-small-en-v1.5`, 384-d, local CPU | README retrieval numbers |
| `LLM_PROVIDER` | `mock` (default): deterministic extractive generator with inline citations | tests, CI, README end-to-end numbers |
| | `litellm`: any LiteLLM model via `LLM_MODEL` (for example `anthropic/claude-sonnet-5-5`) | optional live pass |
| `DATABASE_URL` | unset: SQLite (in-memory or file) | tests, CI, demo |
| | `postgresql://...`: Postgres + pgvector | docker-compose, integration tests |

`fastembed` and `litellm` are optional extras so CI installs neither. The README labels each number with its embedder and generator.

## Approaches considered

- **Embeddings:** hash embedder only (fast, weak dense baseline) vs local bge-small only (credible, needs a download) vs both. Picked by the user: both, with bge-small producing the README retrieval numbers and the hash embedder for CI.
- **Where ACLs live:** post-filter in Python (leaks into ranking and statistics) vs Postgres row-level security (strong, but more moving parts) vs a WHERE predicate in every candidate-selecting query. Picked: the WHERE predicate, behind one function per backend, tested by one contract suite run against both backends. RLS is recorded in the ADR as the next hardening step.
- **Fusion location:** RRF inside one SQL statement vs RRF in Python over two ACL-filtered queries. Picked: Python, so both backends share one fusion implementation and the dense-only baseline reuses the vector query.

## Design

Package: `src/grounded_rag/` (src layout; the brief's `src/ingestion/` etc. become `src/grounded_rag/ingestion/` etc.).

- `ingestion/`: loaders for Markdown (YAML front matter), HTML (`<meta>` tags) and JSON. Required metadata: `doc_id`, `tenant_id`, `allowed_roles`, `effective_date`, `status`, `source_uri`, `title`; optional `varies_by` (for example `plan: [Starter, Pro, Enterprise]`). Documents missing required ACL metadata are rejected. The chunker splits on headings, keeps the heading path, packs paragraphs up to a word budget, and gives positional chunk IDs (`c0`, `c1`, ...). A document hash over its chunks and metadata makes re-ingestion idempotent: unchanged docs are skipped, changed docs are replaced.
- `retrieval/`: `ChunkStore` protocol with `SqliteStore` and `PgStore`. Both expose `lexical_search` and `vector_search`, each taking a `Principal` and applying `tenant_id = ? AND roles overlap` inside the candidate query. SQLite scores BM25 in Python over only the authorized rows, so term statistics never include other tenants. Postgres uses `tsvector` + `ts_rank_cd` and pgvector cosine distance. Fusion: weighted RRF (k=60) multiplied by a status weight (deprecated 0.5) and a recency weight. The reranker blends IDF-weighted query-term coverage with dense similarity and heavily penalises passages missing an exact identifier from the query. The conflict detector compares, across documents, the best quantity-bearing sentence (money, percentage, duration); active vs deprecated resolves as superseded, active vs active is unresolved.
- `generation/`: the gate runs in order: top score below the calibrated threshold → missing required parameter (top passage lists 2+ values of a `varies_by` dimension and the query names none) → unresolved conflict. Each returns `ABSTAINED` with specific clarifying questions built only from authorized passages. Context assembly drops deprecated chunks when an active chunk passed the gate. Generators: mock (extractive, cites `[doc_id:chunk_id]` per sentence) and LiteLLM (prompt requires the same citations). The verifier splits the answer into claims; a claim is supported when it cites a passage that was in context, its numbers and identifiers appear in the cited text, and enough of its content terms do. Unsupported claims are removed and reported; if none survive, the answer becomes `ABSTAINED`.
- `observability/`: a `stage()` context manager that opens a child span and records `<stage>_ms`; the root `rag.query` span carries all timings, tokens and cost, with OpenInference span kinds so Phoenix renders them.
- `api/`: FastAPI `POST /v1/query`. The principal comes from a bearer API key mapped in `GHR_API_KEYS`; the request body cannot carry tenant or roles. No keys configured means every request gets 401.
- `evaluation/`: metrics (Recall@5, MRR, nDCG@5, ACL leakage via an independent oracle built from the corpus files, faithfulness, citation accuracy, abstention precision/recall, answer accuracy, p95 latency, cost/query), a runner over three configurations, a threshold sweep over a separate calibration set, and gates in `evals/gates.json`.

## Calibration

The abstention threshold is calibrated per embedder by sweeping thresholds over `evals/calibration.jsonl` (questions not in the golden set). The chosen values live in code, can be overridden by `ABSTAIN_THRESHOLD`, and are reported, never fitted on the golden set.

## Left to the builder

Exact reranker weights, chunk word budget, corpus wording, the specific golden questions, and the clarifying-question phrasing, provided they stay within the rules above.
