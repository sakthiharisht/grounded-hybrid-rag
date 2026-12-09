---
doc_id: api-rate-limits
tenant_id: acme
allowed_roles: [employee]
effective_date: 2026-01-01
status: active
source_uri: kb://acme/api/rate-limits
title: API Rate Limits
varies_by:
  plan: [Starter, Pro, Enterprise]
---
## Limits per plan

Starter workspaces may send 60 requests per minute, Pro workspaces 600 requests per minute, and Enterprise workspaces 3,000 requests per minute.

## Bursts and headers

Short bursts of up to twice the limit are allowed for 10 seconds. Every response includes the X-RateLimit-Remaining header.
