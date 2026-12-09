from datetime import date

import numpy as np
import pytest
from pydantic import ValidationError

from grounded_rag.models import Chunk, DocumentMeta, Principal


def _meta(**overrides: object) -> DocumentMeta:
    fields: dict[str, object] = {
        "doc_id": "refund-policy",
        "tenant_id": "acme",
        "allowed_roles": ["employee"],
        "effective_date": date(2026, 2, 1),
        "status": "active",
        "source_uri": "kb://acme/refund-policy",
        "title": "Refund Policy",
    }
    fields.update(overrides)
    return DocumentMeta.model_validate(fields)


def test_principal_normalises_and_rejects_blank_roles() -> None:
    principal = Principal(tenant_id=" Acme ", roles=frozenset({"Support", " employee "}))
    assert principal.tenant_id == "acme"
    assert principal.roles == frozenset({"support", "employee"})

    with pytest.raises(ValidationError):
        Principal(tenant_id="acme", roles=frozenset({"  "}))
    with pytest.raises(ValidationError):
        Principal(tenant_id="acme", roles=frozenset())
    with pytest.raises(ValidationError):
        Principal(tenant_id="   ", roles=frozenset({"support"}))


def test_document_meta_normalises_acl_fields_and_requires_roles() -> None:
    meta = _meta(tenant_id="ACME", allowed_roles=["Finance", "finance"])
    assert meta.tenant_id == "acme"
    assert meta.allowed_roles == ("finance",)

    with pytest.raises(ValidationError):
        _meta(allowed_roles=[])
    with pytest.raises(ValidationError):
        _meta(status="draft")


def test_chunk_citation_search_text_and_equality_ignore_embedding() -> None:
    meta = _meta()
    a = Chunk("refund-policy", "c1", ("Annual plans",), "Refunds within 30 days.", meta)
    b = Chunk(
        "refund-policy",
        "c1",
        ("Annual plans",),
        "Refunds within 30 days.",
        meta,
        embedding=np.ones(3, dtype=np.float32),
    )
    assert a.citation == "refund-policy:c1"
    assert a.search_text == "Refund Policy\nAnnual plans\nRefunds within 30 days."
    assert a == b
