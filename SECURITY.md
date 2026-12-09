# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](../../security/advisories/new) for this repository.
Do not open a public issue.

Include what you found, how to reproduce it, and the impact you expect. You should get an
acknowledgement within 5 business days.

## In scope

The things this project claims to guarantee, and any way to break them:

- Retrieving, ranking, citing or revealing a chunk outside the caller's tenant or roles
  (see `docs/adr/0001-sql-layer-acl-enforcement.md`).
- Obtaining a principal other than the one bound to your API key.
- An answer containing a claim the verifier should have removed (fabricated citation, number
  or identifier absent from the cited passage).
- An abstention or clarifying question that discloses a restricted document.
- SQL injection or unparameterised queries in either store.

## Out of scope

- The sample corpus content in `data/corpus` (it is fictional).
- Denial of service by sending many requests: the API ships without rate limiting; put it
  behind a gateway.
- The local Docker Compose stack, which binds to `127.0.0.1` and runs Phoenix without auth
  by default.
