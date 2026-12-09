---
doc_id: api-webhooks
tenant_id: acme
allowed_roles: [employee]
effective_date: 2025-08-01
status: active
source_uri: kb://acme/api/webhooks
title: Webhooks
---
## Delivery and retries

Endpoints must return a 2xx response within 10 seconds. Failed deliveries are retried up to 8 times over 24 hours with exponential backoff.

## Signatures

Each delivery is signed with HMAC-SHA256 in the Acme-Signature header. Reject requests whose signature does not match.
