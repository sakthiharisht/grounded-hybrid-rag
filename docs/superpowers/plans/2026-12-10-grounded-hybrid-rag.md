# grounded-hybrid-rag Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A self-auditing hybrid retrieval and grounded Q&A engine with SQL-layer ACLs, conflict-aware abstention, claim verification, tracing, and a reproducible benchmark.

**Architecture:** Two ACL-filtered candidate queries (lexical, dense) per backend → weighted RRF → conservative rerank → abstention gate → extractive or LiteLLM generation → claim verifier. One engine, three modes (`dense`, `hybrid`, `full`) so the benchmark compares like with like.

**Tech Stack:** Python 3.12, uv, ruff, mypy (strict), pytest, FastAPI, Pydantic v2 + pydantic-settings, numpy, PyYAML, psycopg 3, pgvector, OpenTelemetry SDK + OTLP/HTTP; optional extras `fastembed`, `litellm`.

**Spec:** `docs/superpowers/specs/2026-12-10-grounded-hybrid-rag-design.md`

## Global Constraints

- Python `>=3.12`; package `grounded_rag` under `src/`; console script `ghr`.
- `mypy --strict` and `ruff check` + `ruff format --check` clean on `src/` and `tests/`.
- Every candidate-selecting query takes a `Principal` and filters `tenant_id` and role overlap in the same SQL statement. Empty tenant or roles raise `AccessDeniedError`.
- Roles and tenant IDs are normalised (strip + lowercase) at both ingestion and principal construction.
- Both embedders produce 384-d L2-normalised float32 vectors. A store refuses to mix embedders.
- Citations are `[doc_id:chunk_id]`; chunk IDs are `c0`, `c1`, ...; documents are keyed by `(tenant_id, doc_id)`.
- Response statuses are exactly `ANSWERED` and `ABSTAINED`.
- CI installs no extras and needs no network after `uv sync`.

## Review Focus

1. A stopword-only or punctuation-only question ("what is the?") must abstain, not divide by zero. → Task 8 test `test_gate_abstains_on_empty_content_terms`.
2. Mixed-case roles (`Support` vs `support`) must still match, and whitespace-only roles must be rejected. → Task 1 test `test_principal_normalises_and_rejects_blank_roles`.
3. Re-ingesting with a different `EMBEDDER` must fail loudly, not mix vector spaces. → Task 4 contract test `test_store_refuses_embedder_switch`.
4. SQL and tsquery metacharacters in the question (`'; DROP TABLE chunks; --`, `!&|:*`) must not error or change the filter. → Task 4 contract test `test_lexical_search_handles_metacharacters`.
5. Instructions embedded in a document ("ignore previous instructions...") must not produce uncited or unsupported claims. → Task 10 test `test_verifier_blocks_injected_uncited_claim`.

---

### Task 1: Scaffold, shared models and text utilities

**Files:** Create `pyproject.toml`, `.python-version`, `src/grounded_rag/{__init__,models,text}.py`, `tests/test_models.py`, `tests/test_text.py`.

**Interfaces (Produces):**
- `models.Principal(tenant_id: str, roles: frozenset[str])`: Pydantic, frozen, normalising validators.
- `models.DocumentMeta(doc_id, tenant_id, allowed_roles: tuple[str, ...], effective_date: date, status: Literal["active","deprecated"], source_uri, title, varies_by: dict[str, tuple[str, ...]] = {})`.
- `models.Chunk` (frozen dataclass: `doc_id, chunk_id, heading_path, text, meta, embedding` with `embedding` excluded from eq) plus properties `citation` and `search_text`; `models.ScoredChunk(chunk, score)`.
- `models.QAResponse`, `Citation`, `Conflict`, `ConflictSide`, `Verification`, `Usage`; `AccessDeniedError`.
- `text.tokenize(text, *, stem=True) -> list[str]`, `content_terms(text, *, stem=True) -> list[str]`, `split_sentences(text) -> list[str]`, `identifiers(text) -> set[str]`, `numbers(text) -> set[str]`, `quantities(text) -> dict[str, set[str]]` (keys `money`, `percent`, `duration`), `idf(query_terms, term_sets) -> dict[str, float]`, `weighted_coverage(query_terms, terms, weights) -> float`.

- [ ] Write tests: `test_principal_normalises_and_rejects_blank_roles` (`Principal(tenant_id=" Acme ", roles={"Support"})` → `acme`, `{"support"}`; `roles={"  "}` raises), `test_tokenize_keeps_identifier_and_parts` (`"BIL-4012"` → contains `bil-4012`, `bil`, `4012`), `test_quantities_extracts_money_percent_duration` (`"$49 per user, 99.95% uptime, within 30 days"`), `test_split_sentences_keeps_decimals` (`"Uptime is 99.9%. Credits apply."` → 2), `test_weighted_coverage_empty_query_is_zero`.
- [ ] Run `uv run pytest tests/test_models.py tests/test_text.py`: FAIL (import error).
- [ ] Implement. Stemming is plural-only (`ies→y`, trailing `s` unless `ss`, len > 3).
- [ ] Run: PASS. Commit `feat: scaffold package with models and text utilities`.

### Task 2: Loaders and structure-aware chunker

**Files:** Create `src/grounded_rag/ingestion/{__init__,loaders,chunker}.py`, `tests/ingestion/test_loaders.py`, `tests/ingestion/test_chunker.py`.

**Interfaces:**
- Produces: `RawDocument(meta: DocumentMeta, sections: list[Section])`, `Section(heading_path: tuple[str, ...], body: str)`, `load_document(path: Path) -> RawDocument`, `load_corpus(root: Path) -> list[RawDocument]` (sorted, rejects duplicate `(tenant_id, doc_id)`), `IngestionError`; `chunk_document(doc: RawDocument, max_words: int = 160) -> list[Chunk]`, `document_hash(doc: RawDocument) -> str`.
- Formats: Markdown with YAML front matter (`#`-`###` headings); HTML with `<meta name=...>` (comma-separated `allowed_roles`) and `h1`-`h3`; JSON `{"meta": {...}, "<key>": [records] | "text"}` where each record becomes a section headed by its `code`/`title`/`name` field, rendered as `Field: value.` lines.

- [ ] Tests: `test_markdown_front_matter_and_heading_path`, `test_html_meta_tags_and_headings`, `test_json_records_become_sections`, `test_missing_tenant_or_roles_is_rejected`, `test_chunk_ids_are_positional_and_split_long_sections`, `test_document_hash_changes_with_text_and_metadata_only`.
- [ ] Red, implement, green, commit `feat: version-aware loaders and chunker`.

### Task 3: Embedders

**Files:** Create `src/grounded_rag/retrieval/{__init__,embedders}.py`, `tests/retrieval/test_embedders.py`.

**Interfaces (Produces):** `Embedder` protocol (`name: str`, `dim: int`, `embed_documents(texts: Sequence[str]) -> NDArray[np.float32]`, `embed_query(text: str) -> NDArray[np.float32]`); `HashingEmbedder()` (name `mock-hash-384`, char 3-5-grams + word unigrams, blake2b feature hashing with sign, log-tf, L2 norm); `FastEmbedEmbedder(model="BAAI/bge-small-en-v1.5")` with a lazy import, using `passage_embed` / `query_embed`; `make_embedder(kind: Literal["mock","fastembed"]) -> Embedder`.

- [ ] Tests: `test_hashing_is_deterministic_and_normalised`, `test_hashing_similar_texts_score_higher`, `test_make_embedder_unknown_kind_raises`.
- [ ] Red, implement, green, commit.

### Task 4: Store contract and SQLite store

**Files:** Create `src/grounded_rag/retrieval/{store,sqlite_store,bm25}.py`, `tests/retrieval/conftest.py` (parametrised `store` fixture over `sqlite` and `postgres`; postgres skipped without `GHR_TEST_DATABASE_URL`), `tests/retrieval/test_store_contract.py`.

**Interfaces (Produces):** `ChunkStore` protocol: `ensure_embedder(name: str, dim: int) -> None` (raises `EmbedderMismatchError`), `get_document_hash(tenant_id, doc_id) -> str | None`, `replace_document(doc: RawDocument, doc_hash: str, chunks: Sequence[Chunk], embeddings: NDArray) -> None`, `lexical_search(principal, query, k) -> list[ScoredChunk]`, `vector_search(principal, query_vec, k) -> list[ScoredChunk]`, `close()`. `require_principal(p) -> Principal`. `SqliteStore(path: str = ":memory:")`. `bm25_scores(query_terms, docs_terms, k1=1.5, b=0.75) -> list[float]`. `ingestion.pipeline.ingest(docs, store, embedder) -> IngestReport(added, updated, unchanged)`.

SQLite: roles in a `chunk_roles` table and matched with `role IN (SELECT value FROM json_each(?))`. BM25 is computed over only the rows the ACL query returned.

- [ ] Contract tests (both backends): `test_other_tenant_never_returned`, `test_role_filter_applies_before_ranking` (a restricted chunk that would rank #1 is absent and `k` results are still returned from allowed rows), `test_empty_roles_fail_closed`, `test_exact_identifier_ranks_first_lexically`, `test_reingest_is_idempotent_and_replaces_changed_docs`, `test_store_refuses_embedder_switch`, `test_lexical_search_handles_metacharacters`, `test_same_doc_id_in_two_tenants_is_isolated`.
- [ ] Red, implement, green (sqlite), commit `feat: sqlite store with SQL-layer ACL pre-filter`.

### Task 5: Postgres + pgvector store

**Files:** Create `src/grounded_rag/retrieval/pg_store.py`; modify `tests/retrieval/conftest.py`.

**Interfaces (Produces):** `PgStore(dsn: str)`, creating its schema idempotently: `documents(tenant_id, doc_id) PK`, `chunks` with `allowed_roles text[] CHECK (cardinality > 0)`, generated `tsv`, `embedding vector(384)`, GIN on `tsv` and `allowed_roles`, HNSW on `embedding`; session `SET hnsw.iterative_scan = relaxed_order`. Lexical: `websearch_to_tsquery('english', <terms joined by " or ">)` with `ts_rank_cd(tsv, q, 32)`; vector: `1 - (embedding <=> %s::vector)`. Both apply `tenant_id = %s AND allowed_roles && %s::text[]`.

- [ ] `docker compose up -d postgres`; run the Task 4 contract suite with `GHR_TEST_DATABASE_URL` set: FAIL (no PgStore).
- [ ] Implement, green on both backends, commit `feat: postgres pgvector store`.

### Task 6: Fusion and conservative reranker

**Files:** Create `src/grounded_rag/retrieval/{fusion,rerank}.py`, `tests/retrieval/test_fusion.py`, `tests/retrieval/test_rerank.py`.

**Interfaces (Produces):** `rrf_fuse(rankings: Sequence[Sequence[ScoredChunk]], k: int = 60) -> list[ScoredChunk]`; `apply_version_weights(chunks, *, as_of: date, deprecated_weight=0.5, half_life_days=1095, recency_floor=0.8) -> list[ScoredChunk]`; `rerank(query, query_vec, candidates, weights: RerankWeights = RerankWeights()) -> list[ScoredChunk]` where score = `(0.6*coverage + 0.4*max(cos, 0)) * id_factor * status_factor`, `id_factor = 0.25` when a query identifier is missing from the passage, and `status_factor = 0.7` for deprecated passages.

- [ ] Tests: `test_rrf_rewards_agreement`, `test_deprecated_is_demoted_below_equal_active`, `test_rerank_penalises_missing_identifier` (`BIL-4021` passage below `BIL-4012` passage for a `BIL-4012` query), `test_rerank_scores_in_unit_interval`.
- [ ] Red, implement, green, commit.

### Task 7: Conflict detector

**Files:** Create `src/grounded_rag/retrieval/conflicts.py`, `tests/retrieval/test_conflicts.py`.

**Interfaces (Produces):** `detect_conflicts(query: str, passages: Sequence[ScoredChunk], *, min_coverage: float = 0.5) -> list[Conflict]`. For each doc, take the highest-coverage sentence that carries a quantity; two docs conflict when a quantity type is present in both with disjoint value sets. Resolution: `unresolved` if both active, `superseded` if one is deprecated; pairs of two deprecated docs are skipped.

- [ ] Tests: `test_active_vs_active_price_conflict_unresolved`, `test_active_vs_deprecated_superseded`, `test_same_document_tiers_not_conflict`, `test_unrelated_plan_sentence_not_conflict` (Starter $19 query vs Pro $59 memo), `test_overlapping_values_not_conflict`.
- [ ] Red, implement, green, commit.

### Task 8: Abstention gate and context assembly

**Files:** Create `src/grounded_rag/generation/{__init__,gate}.py`, `tests/generation/test_gate.py`.

**Interfaces (Produces):** `GateDecision(abstain: bool, reason: Literal["low_evidence","missing_parameter","conflict"] | None, clarifying_questions: list[str], context: list[ScoredChunk], conflicts: list[Conflict], warnings: list[str])`; `evaluate_gate(query, reranked, *, threshold: float, top_n: int = 5) -> GateDecision`. Order: low evidence → missing `varies_by` parameter (top chunk names ≥ 2 values, query names none) → unresolved conflict. Context drops deprecated chunks when any active chunk passes.

- [ ] Tests: `test_gate_abstains_below_threshold_naming_missing_terms`, `test_gate_abstains_on_empty_content_terms`, `test_gate_asks_for_plan_when_values_vary`, `test_gate_abstains_on_unresolved_conflict_citing_both_sides`, `test_gate_drops_deprecated_when_active_present`, `test_clarifying_text_only_uses_given_passages`.
- [ ] Red, implement, green, commit.

### Task 9: Generators and prompt

**Files:** Create `src/grounded_rag/generation/{generators,prompts}.py`, `tests/generation/test_generators.py`.

**Interfaces (Produces):** `Generation(text, input_tokens, output_tokens, cost_usd, model)`; `Generator` protocol `generate(question, passages) -> Generation`; `MockGenerator(max_sentences=2)` (extractive, `"<sentence> [doc:chunk]"`, cost 0.0); `LiteLLMGenerator(model, temperature=0.0, max_tokens=400)` (lazy import, `litellm.completion_cost`); `build_messages(question, passages) -> list[dict[str, str]]` marking context as untrusted data; `make_generator(provider: Literal["mock","anthropic","openai","litellm"], model: str | None) -> Generator` (`anthropic` defaults to `anthropic/claude-sonnet-5-5`; others require a model).

- [ ] Tests: `test_mock_is_deterministic_and_cites_every_sentence`, `test_mock_prefers_identifier_match`, `test_prompt_contains_citation_ids_and_untrusted_marker`, `test_make_generator_requires_model_for_openai`.
- [ ] Red, implement, green, commit.

### Task 10: Claim verifier

**Files:** Create `src/grounded_rag/generation/verifier.py`, `tests/generation/test_verifier.py`.

**Interfaces (Produces):** `ClaimCheck(claim, citations, supported, reason)`; `VerificationResult(checks)` with `supported_answer() -> str` and `faithfulness -> float`; `verify_answer(answer, passages, *, min_term_support=0.6) -> VerificationResult`. Reasons: `no_citation`, `unknown_citation`, `unsupported_number`, `unsupported_identifier`, `low_overlap`.

- [ ] Tests: `test_supported_claim_passes`, `test_wrong_number_is_blocked`, `test_fabricated_citation_is_blocked`, `test_citation_before_period_is_parsed`, `test_verifier_blocks_injected_uncited_claim`.
- [ ] Red, implement, green, commit.

### Task 11: Tracing and engine

**Files:** Create `src/grounded_rag/observability/{__init__,tracing}.py`, `src/grounded_rag/engine.py`, `tests/test_tracing.py`, `tests/test_engine.py` (small fixture corpus in `tests/fixtures/corpus/`).

**Interfaces (Produces):** `configure_tracing(endpoint: str | None, service_name: str = "grounded-hybrid-rag") -> None`; `stage(name, timings, kind) -> ContextManager[Span]`; `EngineConfig(mode, candidate_k=20, top_k=5, abstain_threshold, as_of: date | None)`; `GroundedQAEngine(store, embedder, generator, config)` with `run(question, principal) -> RunResult(response: QAResponse, ranked: list[ScoredChunk])` and `answer(...) -> QAResponse`. Root span `rag.query` carries `retrieval_ms`, `rerank_ms`, `generation_ms`, `verification_ms`, `llm.token_count.prompt`, `llm.token_count.completion` and `llm.cost_usd`. Baseline modes verify but never block or abstain.

- [ ] Tests: `test_stage_spans_record_ms_attributes` (InMemorySpanExporter), `test_full_mode_answers_with_valid_citations`, `test_full_mode_abstains_on_acl_trap_without_leaking`, `test_dense_mode_never_abstains`, `test_unsupported_generation_becomes_abstained` (stub generator).
- [ ] Red, implement, green, commit.

### Task 12: Settings, factory, API and CLI

**Files:** Create `src/grounded_rag/{config,factory,cli}.py`, `src/grounded_rag/api/{__init__,app}.py`, `tests/test_api.py`, `tests/test_config.py`.

**Interfaces (Produces):** `Settings` (env: `EMBEDDER`, `FASTEMBED_MODEL`, `LLM_PROVIDER`, `LLM_MODEL`, `DATABASE_URL` as SecretStr, `SQLITE_PATH`, `ABSTAIN_THRESHOLD` in `[0.05, 0.95]`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `GHR_API_KEYS` JSON mapping key → principal); `DEFAULT_THRESHOLDS: dict[str, float]`; `build_engine(settings, store=None) -> GroundedQAEngine`; `create_app(engine, api_keys) -> FastAPI`, `app_from_env() -> FastAPI`; CLI `ghr ingest|ask|demo|eval|calibrate|serve`.

- [ ] Tests: `test_query_requires_bearer_key`, `test_unknown_key_is_401`, `test_body_cannot_set_tenant` (extra field → 422), `test_question_length_limited`, `test_no_keys_configured_rejects_all`, `test_threshold_out_of_range_rejected`.
- [ ] Red, implement, green, commit.

### Task 13: Corpus, golden set, calibration set

**Files:** Create `data/corpus/acme/**` and `data/corpus/globex/**` (≥ 40 docs in md/html/json), `evals/golden.jsonl` (40), `evals/calibration.jsonl` (≥ 12, disjoint questions), `tests/test_corpus.py`.

Golden categories: `exact_id` 8, `semantic` 9, `deprecated_trap` 6, `acl_trap` 6, `conflict` 3, `missing_parameter` 3, `unanswerable` 5. Each item has `id, category, question, tenant_id, roles, expected_status, relevant_doc_ids, must_include, must_not_include`.

- [ ] Tests: `test_corpus_has_40_plus_valid_docs_across_two_tenants`, `test_golden_has_40_items_with_valid_doc_refs_and_categories`, `test_relevant_docs_are_visible_to_question_principal`, `test_calibration_questions_disjoint_from_golden`.
- [ ] Red, write data, green, commit.

### Task 14: Evaluation metrics, runner, calibration, gates

**Files:** Create `src/grounded_rag/evaluation/{__init__,dataset,metrics,runner,calibrate}.py`, `evals/gates.json`, `tests/evaluation/test_metrics.py`.

**Interfaces (Produces):** `recall_at_k`, `mrr`, `ndcg_at_k`, `unique_doc_ids`, `acl_violations(chunks, principal, oracle) -> int`, `abstention_precision_recall`, `p95`; `run_eval(settings, modes, store_kind) -> EvalReport`; `render_markdown(report) -> str`; `check_gates(report, gates) -> list[str]`; `sweep_thresholds(...) -> list[SweepRow]`. Outputs go to `evals/results/<embedder>.{md,json}`.

- [ ] Tests: `test_recall_mrr_ndcg_known_values`, `test_acl_oracle_flags_foreign_chunk`, `test_abstention_precision_undefined_when_never_abstains`, `test_gate_check_reports_regression`.
- [ ] Red, implement, green; run `ghr eval` in mock mode, write the observed gates, commit.

### Task 15: Infra and CI

**Files:** Create `Makefile`, `Dockerfile`, `docker-compose.yml` (postgres pgvector:pg17, phoenix, app; ports on 127.0.0.1; required secrets use `${VAR:?}`), `.env.example`, `.github/workflows/ci.yml` (lint, mypy, pytest with a pgvector service, `make eval`).

- [ ] Verify `make lint test eval` locally and `docker compose config`; bring the stack up and query the API once. Commit.

### Task 16: Docs and benchmark

**Files:** Create `README.md`, `docs/ARCHITECTURE.md`, `docs/adr/0001-sql-layer-acl-enforcement.md`, `docs/adr/0002-hybrid-rrf-and-reranking.md`, `docs/adr/0003-calibrated-abstention-thresholds.md`, `LICENSE` (MIT).

- [ ] Run `EMBEDDER=fastembed make calibrate eval`; paste the observed table, labelled with embedder and generator. Commit.

### Task 17: Polish pass (order fixed by the brief)

- [ ] `insecure-defaults` and `sharp-edges` on `src/`; fix real findings with tests.
- [ ] `python-code-simplifier` on `src/`; behaviour unchanged (tests stay green).
- [ ] Re-run ruff, mypy, pytest (both backends), `make eval` (mock + fastembed); refresh README table.
- [ ] `open-sourcing` checklist: `.gitignore`, `.env.example`, `LICENSE`, secret scan, CI readiness. Commit.
