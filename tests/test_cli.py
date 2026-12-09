import json
from pathlib import Path

import pytest

from grounded_rag.cli import main

DOC = """---
doc_id: refund-policy-v3
tenant_id: acme
allowed_roles: [employee]
effective_date: 2026-02-01
status: active
source_uri: kb://acme/refund-policy-v3
title: Refund Policy
---
## Annual plans

Annual plans may request a full refund within 30 days of the invoice date.
"""


def test_cli_ingest_is_idempotent_then_ask_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "acme").mkdir(parents=True)
    (corpus / "acme" / "refund.md").write_text(DOC, encoding="utf-8")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "ghr.sqlite"))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert main(["ingest", "--corpus", str(corpus)]) == 0
    assert "added 1, updated 0, unchanged 0, removed 0" in capsys.readouterr().out
    assert main(["ingest", "--corpus", str(corpus)]) == 0
    assert "added 0, updated 0, unchanged 1" in capsys.readouterr().out

    question = "What is the refund window for annual plans?"
    assert main(["ask", question, "--tenant", "acme", "--roles", "employee"]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["status"] == "ANSWERED"
    assert "30 days" in response["answer"]

    assert main(["ask", question, "--tenant", "globex", "--roles", "employee"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ABSTAINED"
