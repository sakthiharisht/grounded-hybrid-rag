"""The storage contract every backend implements.

Security invariant: ``lexical_search`` and ``vector_search`` apply the principal's
tenant and role filter inside the query that selects candidates, before any
scoring or LIMIT. Nothing outside the caller's scope is ever ranked.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from grounded_rag.models import AccessDeniedError, Chunk, DocumentMeta, Principal, ScoredChunk


class EmbedderMismatchError(RuntimeError):
    """The index was built with a different embedder than the one now in use."""


def require_principal(principal: Principal) -> Principal:
    """Fail closed: refuse to search without a tenant and at least one non-blank role."""
    roles = principal.roles
    if (
        not isinstance(principal.tenant_id, str)
        or not principal.tenant_id.strip()
        or not isinstance(roles, (set, frozenset))
        or not roles
        or any(not isinstance(role, str) or not role.strip() for role in roles)
    ):
        raise AccessDeniedError("a tenant and at least one role are required to search")
    return principal


def require_k(k: int) -> int:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return k


def require_matching_chunks(
    meta: DocumentMeta, chunks: Sequence[Chunk], embeddings: NDArray[np.float32]
) -> None:
    """Refuse a replacement whose chunks or embeddings do not line up with the document."""
    if len(chunks) != len(embeddings):
        raise ValueError("one embedding per chunk is required")
    if any(c.doc_id != meta.doc_id for c in chunks):
        raise ValueError("every chunk must belong to the document being replaced")


class ChunkStore(Protocol):
    def ensure_embedder(self, name: str, dim: int) -> None:
        """Record the embedder on first ingest; raise if a different one built the index."""

    def check_embedder(self, name: str, dim: int) -> None:
        """Read-only: raise if the index was built by a different embedder."""

    def get_document_hash(self, tenant_id: str, doc_id: str) -> str | None: ...

    def replace_document(
        self,
        meta: DocumentMeta,
        doc_hash: str,
        chunks: Sequence[Chunk],
        embeddings: NDArray[np.float32],
    ) -> None: ...

    def list_documents(self) -> list[tuple[str, str]]: ...

    def delete_document(self, tenant_id: str, doc_id: str) -> None: ...

    def lexical_search(self, principal: Principal, query: str, k: int) -> list[ScoredChunk]: ...

    def vector_search(
        self, principal: Principal, query_vec: NDArray[np.float32], k: int
    ) -> list[ScoredChunk]: ...

    def close(self) -> None: ...
