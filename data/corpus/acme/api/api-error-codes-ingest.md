---
doc_id: api-error-codes-ingest
tenant_id: acme
allowed_roles: [employee]
effective_date: 2026-03-01
status: active
source_uri: kb://acme/api/errors/ingest
title: Ingest API Error Codes
---
## ING-2004

Payload too large (HTTP 413). The maximum request size is 10 MB; split larger batches.

## ING-2005

Schema validation failed (HTTP 422). The response lists each invalid field.

## ING-2040

Rate limit exceeded (HTTP 429). Wait for the number of seconds in the Retry-After header, then retry.
