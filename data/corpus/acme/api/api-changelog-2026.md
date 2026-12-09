---
doc_id: api-changelog-2026
tenant_id: acme
allowed_roles: [employee]
effective_date: 2026-03-15
status: active
source_uri: kb://acme/api/changelog-2026
title: API Changelog 2026
---
## 2026.03

- BIL-4021 now returns HTTP 422 instead of 400.
- New error BIL-4030 is returned for expired coupons.
- AUTH-1010 error message now names the unverified domain.

## 2026.01

- The ING-2004 payload limit was raised from 5 MB to 10 MB.
- BIL-4012 is now also returned when bulk invites would exceed the seat limit.
- AUTH-1003 responses include a hint to use the refresh token.
