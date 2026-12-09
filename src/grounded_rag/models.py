"""Domain types shared by ingestion, retrieval, generation and the API."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

Status = Literal["active", "deprecated"]
AnswerStatus = Literal["ANSWERED", "ABSTAINED"]
AbstainReason = Literal["low_evidence", "missing_parameter", "conflict", "unsupported"]

DOC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class AccessDeniedError(PermissionError):
    """The caller has no tenant or no roles, so nothing may be searched."""


def _normalise_id(value: str, what: str) -> str:
    normalised = value.strip().lower()
    if not normalised:
        raise ValueError(f"{what} must not be blank")
    return normalised


def _normalise_roles(values: Iterable[str]) -> list[str]:
    roles = sorted({_normalise_id(v, "role") for v in values})
    if not roles:
        raise ValueError("at least one role is required")
    return roles


class Principal(BaseModel):
    """Who is asking. Built from a verified credential, never from the request body."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    roles: frozenset[str]

    @field_validator("tenant_id")
    @classmethod
    def _tenant(cls, value: str) -> str:
        return _normalise_id(value, "tenant_id")

    @field_validator("roles")
    @classmethod
    def _roles(cls, value: frozenset[str]) -> frozenset[str]:
        return frozenset(_normalise_roles(value))


class DocumentMeta(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    tenant_id: str
    allowed_roles: tuple[str, ...]
    effective_date: date
    status: Status
    source_uri: str
    title: str
    varies_by: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    @field_validator("doc_id")
    @classmethod
    def _doc_id(cls, value: str) -> str:
        if not DOC_ID_RE.match(value):
            raise ValueError(f"doc_id {value!r} must match {DOC_ID_RE.pattern}")
        return value

    @field_validator("tenant_id")
    @classmethod
    def _tenant(cls, value: str) -> str:
        return _normalise_id(value, "tenant_id")

    @field_validator("allowed_roles")
    @classmethod
    def _roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_normalise_roles(value))


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_id: str
    chunk_id: str
    heading_path: tuple[str, ...]
    text: str
    meta: DocumentMeta
    embedding: NDArray[np.float32] | None = field(default=None, compare=False, repr=False)

    @property
    def citation(self) -> str:
        return f"{self.doc_id}:{self.chunk_id}"

    @property
    def search_text(self) -> str:
        """Title and heading path give short sections the context they need to be found."""
        return "\n".join((self.meta.title, *self.heading_path, self.text))


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    title: str
    source_uri: str
    status: Status
    effective_date: date


class ConflictSide(BaseModel):
    doc_id: str
    chunk_id: str
    status: Status
    effective_date: date
    sentence: str
    values: list[str]


class Conflict(BaseModel):
    quantity: str
    resolution: Literal["superseded", "unresolved"]
    sides: list[ConflictSide]


class Verification(BaseModel):
    supported_claims: int
    unsupported_claims: list[str]
    faithfulness: float


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str | None = None


class QAResponse(BaseModel):
    status: AnswerStatus
    answer: str | None = None
    abstain_reason: AbstainReason | None = None
    clarifying_questions: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    verification: Verification | None = None
    usage: Usage = Field(default_factory=Usage)
    timings_ms: dict[str, float] = Field(default_factory=dict)
