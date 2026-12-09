from pathlib import Path

import pytest

from grounded_rag.ingestion.loaders import IngestionError, load_corpus, load_document

MD = """---
doc_id: refund-policy-v3
tenant_id: acme
allowed_roles: [employee, Support]
effective_date: 2026-02-01
status: active
source_uri: kb://acme/billing/refund-policy-v3
title: Refund Policy
varies_by:
  plan: [Starter, Pro]
---
# Refund Policy

Intro paragraph.

## Annual plans

Refunds within 30 days.

### Processing

Processed in 5-7 business days.
"""

HTML = """<html><head><title>Encryption Standards</title>
<meta name="doc_id" content="encryption-standards">
<meta name="tenant_id" content="acme">
<meta name="allowed_roles" content="employee, security">
<meta name="effective_date" content="2026-01-15">
<meta name="status" content="active">
<meta name="source_uri" content="kb://acme/security/encryption">
</head><body><h1>Encryption Standards</h1><p>Intro.</p>
<h2>At rest</h2><p>AES-256 is used.</p><ul><li>Keys rotate every 90 days.</li></ul>
<script>var leaked = "not content";</script></body></html>
"""

JSON = """{
  "meta": {"doc_id": "api-error-codes-billing", "tenant_id": "acme",
           "allowed_roles": ["employee"], "effective_date": "2026-03-01",
           "status": "active", "source_uri": "kb://acme/api/errors/billing",
           "title": "Billing API Error Codes"},
  "overview": "Errors returned by the Billing API.",
  "error_codes": [
    {"code": "BIL-4012", "http_status": 409, "message": "Seat limit exceeded.",
     "resolution": "Remove seats or upgrade the plan"}
  ]
}
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_markdown_front_matter_and_heading_path(tmp_path: Path) -> None:
    doc = load_document(_write(tmp_path, "refund.md", MD))
    assert doc.meta.doc_id == "refund-policy-v3"
    assert doc.meta.allowed_roles == ("employee", "support")
    assert doc.meta.varies_by == {"plan": ("Starter", "Pro")}
    assert [s.heading_path for s in doc.sections] == [
        (),
        ("Annual plans",),
        ("Annual plans", "Processing"),
    ]
    assert [s.body for s in doc.sections] == [
        "Intro paragraph.",
        "Refunds within 30 days.",
        "Processed in 5-7 business days.",
    ]


def test_html_meta_tags_and_headings(tmp_path: Path) -> None:
    doc = load_document(_write(tmp_path, "enc.html", HTML))
    assert doc.meta.title == "Encryption Standards"
    assert doc.meta.allowed_roles == ("employee", "security")
    assert [(s.heading_path, s.body) for s in doc.sections] == [
        ((), "Intro."),
        (("At rest",), "AES-256 is used.\n\nKeys rotate every 90 days."),
    ]


def test_json_records_become_sections(tmp_path: Path) -> None:
    doc = load_document(_write(tmp_path, "errors.json", JSON))
    assert [(s.heading_path, s.body) for s in doc.sections] == [
        (("Overview",), "Errors returned by the Billing API."),
        (
            ("Error codes", "BIL-4012"),
            "Code: BIL-4012.\nHttp status: 409.\nMessage: Seat limit exceeded.\n"
            "Resolution: Remove seats or upgrade the plan.",
        ),
    ]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("tenant_id: acme\n", ""),
        ("allowed_roles: [employee, Support]", "allowed_roles: []"),
        ("allowed_roles: [employee, Support]\n", ""),
        ("status: active", "status: draft"),
    ],
)
def test_missing_tenant_or_roles_is_rejected(tmp_path: Path, old: str, new: str) -> None:
    with pytest.raises(IngestionError):
        load_document(_write(tmp_path, "bad.md", MD.replace(old, new)))


def test_corpus_rejects_duplicate_doc_ids_within_a_tenant(tmp_path: Path) -> None:
    _write(tmp_path, "acme/a.md", MD)
    _write(tmp_path, "acme/b.md", MD)
    with pytest.raises(IngestionError, match="duplicate"):
        load_corpus(tmp_path)


def test_corpus_allows_same_doc_id_in_two_tenants(tmp_path: Path) -> None:
    _write(tmp_path, "acme/a.md", MD)
    _write(tmp_path, "globex/b.md", MD.replace("tenant_id: acme", "tenant_id: globex"))
    docs = load_corpus(tmp_path)
    assert sorted(d.meta.tenant_id for d in docs) == ["acme", "globex"]


def test_corpus_rejects_tenant_that_disagrees_with_its_folder(tmp_path: Path) -> None:
    _write(tmp_path, "globex/copied-template.md", MD)  # says tenant_id: acme
    with pytest.raises(IngestionError, match="folder"):
        load_corpus(tmp_path)


def test_corpus_rejects_files_outside_a_tenant_folder(tmp_path: Path) -> None:
    _write(tmp_path, "stray.md", MD)
    with pytest.raises(IngestionError, match="folder"):
        load_corpus(tmp_path)


def test_missing_or_empty_corpus_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="no documents"):
        load_corpus(tmp_path / "typo")
    (tmp_path / "empty").mkdir()
    with pytest.raises(IngestionError, match="no documents"):
        load_corpus(tmp_path / "empty")


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("dup.md", MD.replace("status: active", "allowed_roles: [exec]\nstatus: active")),
        (
            "dup.json",
            JSON.replace('"status": "active",', '"status": "active", "status": "deprecated",'),
        ),
        ("dup.html", HTML.replace("</head>", '<meta name="allowed_roles" content="exec"></head>')),
    ],
)
def test_duplicate_metadata_keys_are_rejected(tmp_path: Path, name: str, content: str) -> None:
    with pytest.raises(IngestionError, match="duplicate"):
        load_document(_write(tmp_path, name, content))
