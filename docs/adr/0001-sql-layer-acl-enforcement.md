# ADR 0001: Enforce tenant and role ACLs inside the candidate query

- Status: accepted
- Date: 2026-12-10

## Context

Most RAG demos retrieve the top *k* passages and then drop the ones the user may not
see. That ordering leaks in three ways:

1. **Content**: any code path that forgets the post-filter (a debug endpoint, a new
   reranker, a logging statement) exposes another tenant's text.
2. **Ranking**: filtering after `LIMIT k` returns fewer than *k* results whenever
   restricted passages ranked high. The missing slots reveal that something relevant
   exists, and recall drops for no visible reason.
3. **Statistics**: BM25 IDF computed over the whole corpus lets one tenant's documents
   shift another tenant's scores.

## Decision

Every query that selects candidates carries the principal's predicate in its own
`WHERE` clause, before scoring and `LIMIT`:

- Postgres: `c.tenant_id = %(tenant_id)s AND c.allowed_roles && %(roles)s::text[]`, in
  both the `tsvector` query and the pgvector query (`src/grounded_rag/retrieval/pg_store.py`).
- SQLite fallback: `c.tenant_id = :tenant_id AND EXISTS (... r.role IN (SELECT value FROM
  json_each(:roles)))`. BM25 and cosine are then computed over only those rows, so corpus
  statistics never include another tenant (`sqlite_store.py`).

Supporting rules:

- **Fail closed.** `require_principal` raises `AccessDeniedError` on a blank tenant or
  an empty or blank role set, in the store and again in the engine.
- **Identity from credentials only.** The API derives the principal from a bearer API
  key. The request model forbids extra fields, so a body carrying `tenant_id` or
  `roles` is rejected with 422.
- **Documents are keyed by `(tenant_id, doc_id)`**, so two tenants may reuse a
  `doc_id` and re-ingesting one never touches the other.
- **No unlabelled data.** The loader rejects any document without a tenant, a non-empty
  role list and a valid status.
- **One contract, every backend.** `tests/retrieval/test_store_contract.py` runs the same
  ACL tests against SQLite and against real Postgres + pgvector (CI service container).
  `test_role_filter_applies_before_ranking` asserts that *k* results still come back when
  the best match is restricted, which a post-filter cannot satisfy.
- **Independent audit.** The eval runner checks every returned and cited chunk against
  metadata read from the corpus files, not the store's copy, and reports the ACL
  leakage rate. CI fails if it is above 0.

## Consequences

- With HNSW, Postgres applies the filter during the index scan. pgvector 0.8's
  `hnsw.iterative_scan = relaxed_order` (set per connection) keeps scanning until enough
  rows pass, so filtered recall does not collapse for small tenants.
- The SQLite fallback reads all authorized rows per query. That is fine for tests and
  demos, not for large corpora.
- Abstention messages are built only from the caller's words and passages they may see,
  so "I don't know" never confirms that a restricted document exists.

## Alternatives considered

- **Post-filtering in Python.** Rejected for the three leaks above.
- **Postgres row-level security.** It is stronger, because it holds even against a buggy
  query, but needs per-request `SET LOCAL` of the tenant, a non-owner database role and
  pool hygiene. It is the recommended next hardening step and layers on top of this
  decision.
- **One index per tenant.** Clean isolation, but it multiplies indexes and does not cover
  role-level ACLs within a tenant.
