"""The grounded Q&A pipeline.

Modes exist so the benchmark compares like with like:

- ``dense``: vector search only, then generate. Never abstains on its own.
- ``hybrid``: lexical + dense fused with RRF and version weights, then generate.
- ``full``: hybrid, then rerank, the abstention gate and an enforcing claim verifier.

All modes search through the same ACL-filtered store calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from grounded_rag.generation.gate import evaluate_gate, validate_threshold
from grounded_rag.generation.generators import INSUFFICIENT_CONTEXT, Generator
from grounded_rag.generation.verifier import verify_answer
from grounded_rag.models import (
    AnswerStatus,
    Citation,
    Conflict,
    Principal,
    QAResponse,
    ScoredChunk,
    Usage,
    Verification,
)
from grounded_rag.observability.tracing import stage, tracer
from grounded_rag.retrieval.embedders import Embedder
from grounded_rag.retrieval.fusion import apply_version_weights, rrf_fuse
from grounded_rag.retrieval.rerank import rerank
from grounded_rag.retrieval.store import ChunkStore, require_principal

Mode = Literal["dense", "hybrid", "full"]

UNSUPPORTED_QUESTION = (
    "The documents I found do not support a verifiable answer. Can you rephrase or narrow "
    "the question?"
)


@dataclass(frozen=True)
class EngineConfig:
    abstain_threshold: float
    mode: Mode = "full"
    candidate_k: int = 20
    top_k: int = 5
    as_of: date | None = None

    def __post_init__(self) -> None:
        try:
            validate_threshold(self.abstain_threshold)
        except ValueError as exc:
            raise ValueError(f"abstain_threshold: {exc}") from exc
        for name in ("candidate_k", "top_k"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True)
class RunResult:
    response: QAResponse
    ranked: list[ScoredChunk] = field(default_factory=list)


def _citation(hit: ScoredChunk) -> Citation:
    meta = hit.chunk.meta
    return Citation(
        doc_id=hit.chunk.doc_id,
        chunk_id=hit.chunk.chunk_id,
        title=meta.title,
        source_uri=meta.source_uri,
        status=meta.status,
        effective_date=meta.effective_date,
    )


class GroundedQAEngine:
    def __init__(
        self, store: ChunkStore, embedder: Embedder, generator: Generator, config: EngineConfig
    ) -> None:
        # Querying another embedder's vector space fails silently (everything abstains), so
        # refuse it up front, exactly as ingestion does.
        store.check_embedder(embedder.name, embedder.dim)
        self.store = store
        self.embedder = embedder
        self.generator = generator
        self.config = config

    def answer(self, question: str, principal: Principal) -> QAResponse:
        return self.run(question, principal).response

    def run(self, question: str, principal: Principal) -> RunResult:
        principal = require_principal(principal)
        timings: dict[str, float] = {}
        with tracer.start_as_current_span("rag.query") as root:
            root.set_attribute("openinference.span.kind", "CHAIN")
            root.set_attribute("input.value", question)
            root.set_attribute("rag.mode", self.config.mode)
            root.set_attribute("rag.tenant_id", principal.tenant_id)
            result = self._run(question, principal, timings)
            response = result.response
            response.timings_ms = timings
            for key, value in timings.items():
                root.set_attribute(key, value)
            root.set_attribute("rag.status", response.status)
            root.set_attribute("llm.token_count.prompt", response.usage.input_tokens)
            root.set_attribute("llm.token_count.completion", response.usage.output_tokens)
            root.set_attribute("llm.cost_usd", response.usage.cost_usd)
        return result

    def _run(self, question: str, principal: Principal, timings: dict[str, float]) -> RunResult:
        cfg = self.config
        with stage("retrieval", timings, kind="RETRIEVER") as span:
            query_vec = self.embedder.embed_query(question)
            dense = self.store.vector_search(principal, query_vec, cfg.candidate_k)
            if cfg.mode == "dense":
                candidates = dense
            else:
                lexical = self.store.lexical_search(principal, question, cfg.candidate_k)
                as_of = cfg.as_of or date.today()
                candidates = apply_version_weights(rrf_fuse([lexical, dense]), as_of=as_of)
            span.set_attribute("retrieval.documents", [h.chunk.citation for h in candidates])

        if cfg.mode != "full":
            ranked = candidates[: cfg.top_k]
            return self._generate(question, ranked, ranked, timings, enforce=False)

        with stage("rerank", timings, kind="RERANKER"):
            reranked = rerank(question, query_vec, candidates[: cfg.candidate_k])
            decision = evaluate_gate(
                question, reranked, threshold=cfg.abstain_threshold, top_n=cfg.top_k
            )
        ranked = reranked[: cfg.top_k]
        if decision.abstain:
            response = QAResponse(
                status="ABSTAINED",
                abstain_reason=decision.reason,
                clarifying_questions=decision.clarifying_questions,
                conflicts=decision.conflicts,
            )
            return RunResult(response, ranked)
        return self._generate(
            question,
            decision.context,
            ranked,
            timings,
            enforce=True,
            conflicts=decision.conflicts,
            warnings=decision.warnings,
        )

    def _generate(
        self,
        question: str,
        context: Sequence[ScoredChunk],
        ranked: list[ScoredChunk],
        timings: dict[str, float],
        *,
        enforce: bool,
        conflicts: Sequence[Conflict] = (),
        warnings: Sequence[str] = (),
    ) -> RunResult:
        with stage("generation", timings, kind="LLM"):
            generation = self.generator.generate(question, context)
        with stage("verification", timings, kind="GUARDRAIL"):
            verification = verify_answer(generation.text, context, question=question)

        usage = Usage(
            input_tokens=generation.input_tokens,
            output_tokens=generation.output_tokens,
            cost_usd=generation.cost_usd,
            model=generation.model,
        )
        report = Verification(
            supported_claims=sum(c.supported for c in verification.checks),
            unsupported_claims=[c.sentence for c in verification.unsupported],
            faithfulness=verification.faithfulness,
        )

        def respond(status: AnswerStatus, **fields: Any) -> RunResult:
            fields.setdefault("warnings", list(warnings))
            response = QAResponse(
                status=status,
                usage=usage,
                verification=report,
                conflicts=list(conflicts),
                **fields,
            )
            return RunResult(response, ranked)

        if generation.text.strip() == INSUFFICIENT_CONTEXT:
            return respond(
                "ABSTAINED",
                abstain_reason="low_evidence",
                clarifying_questions=[UNSUPPORTED_QUESTION],
            )
        checks = [c for c in verification.checks if c.supported or not enforce]
        if not checks:
            return respond(
                "ABSTAINED",
                abstain_reason="unsupported",
                clarifying_questions=[UNSUPPORTED_QUESTION],
            )
        notes = list(warnings)
        if not enforce:
            notes.append(
                f"baseline mode '{self.config.mode}': no abstention gate or claim enforcement; "
                "use for evaluation only"
            )
        elif verification.unsupported:
            notes.append(
                f"{len(verification.unsupported)} unsupported claim(s) removed by the verifier"
            )
        by_citation = {hit.chunk.citation: hit for hit in context}
        cited = dict.fromkeys(c for check in checks for c in check.citations if c in by_citation)
        return respond(
            "ANSWERED",
            answer=verification.supported_answer() if enforce else generation.text,
            citations=[_citation(by_citation[c]) for c in cited],
            warnings=notes,
        )
