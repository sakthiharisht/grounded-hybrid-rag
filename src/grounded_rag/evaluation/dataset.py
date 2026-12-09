"""Golden and calibration question sets (JSONL, one item per line)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from grounded_rag.models import AnswerStatus, Principal

Category = Literal[
    "exact_id",
    "semantic",
    "deprecated_trap",
    "acl_trap",
    "conflict",
    "missing_parameter",
    "unanswerable",
]


class EvalItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    category: Category
    question: str
    tenant_id: str
    roles: list[str]
    expected_status: AnswerStatus
    relevant_doc_ids: list[str] = []
    must_include: list[str] = []
    must_not_include: list[str] = []

    @property
    def principal(self) -> Principal:
        return Principal(tenant_id=self.tenant_id, roles=frozenset(self.roles))


def load_items(path: Path) -> list[EvalItem]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalItem.model_validate_json(line) for line in lines if line.strip()]
