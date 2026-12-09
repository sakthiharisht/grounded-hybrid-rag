# Contributing

## Setup

```bash
uv sync                 # core + dev tools, no model downloads
make lint test eval     # what CI runs
make setup              # optional: fastembed + litellm extras
make test-pg            # optional: store contract suite on Postgres (needs Docker and .env)
```

## Rules of the road

- **Test first.** Every behaviour change starts with a failing test. Store behaviour goes in
  `tests/retrieval/test_store_contract.py`, so it runs against both SQLite and Postgres.
- **Keep the ACL invariant.** Any new query that selects candidates must filter tenant and
  roles in its own SQL, before ranking, and must be covered by the contract suite
  (ADR 0001).
- **Gates are a contract.** `make eval` fails CI if Recall@5 or abstention precision
  regresses or ACL leakage rises above 0. If a change legitimately moves the numbers
  (new corpus documents, a new reranker), update `evals/gates.json`, regenerate the results
  in `evals/results/`, refresh the README table, and explain why in the PR.
- **Never tune on the golden set.** Thresholds come from `make calibrate` on
  `evals/calibration.jsonl`. If you change the reranker or the embedder, recalibrate.
- **Corpus layout.** Documents live in `data/corpus/<tenant_id>/` and their `tenant_id`
  must match the folder.
- **Style.** `ruff` (lint + format, line length 100) and `mypy --strict` must be clean.

## Architecture decisions

Significant design changes get a short ADR in `docs/adr/` (context, decision, consequences,
alternatives).
