"""Run the golden set through every pipeline mode and report retrieval and end-to-end metrics."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from statistics import fmean
from typing import Any

from grounded_rag.config import Settings
from grounded_rag.engine import EngineConfig, GroundedQAEngine, Mode
from grounded_rag.evaluation.dataset import EvalItem
from grounded_rag.evaluation.metrics import (
    abstention_precision_recall,
    acl_violations,
    answer_correct,
    mrr,
    ndcg_at_k,
    p95,
    recall_at_k,
    unique_doc_ids,
)
from grounded_rag.factory import build_store
from grounded_rag.generation.generators import make_generator
from grounded_rag.generation.verifier import verify_answer
from grounded_rag.ingestion.loaders import load_corpus
from grounded_rag.ingestion.pipeline import ingest
from grounded_rag.retrieval.embedders import make_embedder
from grounded_rag.retrieval.sqlite_store import SqliteStore
from grounded_rag.retrieval.store import ChunkStore

MODES: tuple[Mode, ...] = ("dense", "hybrid", "full")
MODE_LABELS: dict[str, str] = {
    "dense": "Dense-only",
    "hybrid": "Hybrid RRF",
    "full": "Hybrid + Rerank + Abstention",
}
EVAL_AS_OF = date(2026, 12, 1)  # pinned so recency weighting is reproducible
K = 5


@dataclass(frozen=True)
class ModeMetrics:
    mode: str
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    acl_leakage_rate: float
    faithfulness: float
    citation_accuracy: float
    abstention_precision: float | None
    abstention_recall: float
    answer_accuracy: float
    p95_latency_ms: float
    cost_per_query_usd: float
    tokens_per_query: float


@dataclass
class EvalReport:
    embedder: str
    generator: str
    store: str
    threshold: float
    n_questions: int
    modes: list[ModeMetrics] = field(default_factory=list)
    questions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _open_store(settings: Settings, store_kind: str) -> ChunkStore:
    if store_kind == "sqlite":
        return SqliteStore()
    if settings.database_url is None:
        raise ValueError("--store postgres needs DATABASE_URL")
    return build_store(settings)


def _mode_metrics(mode: str, rows: list[dict[str, Any]]) -> ModeMetrics:
    with_docs = [r for r in rows if r["relevant"]]
    answered = [r for r in rows if r["status"] == "ANSWERED"]
    cited = [r for r in answered if r["relevant"] and r["cited"]]
    precision, recall = abstention_precision_recall(
        [(r["expected_status"] == "ABSTAINED", r["status"] == "ABSTAINED") for r in rows]
    )
    return ModeMetrics(
        mode=mode,
        recall_at_5=fmean(recall_at_k(r["ranked"], r["relevant"], K) for r in with_docs),
        mrr=fmean(mrr(r["ranked"], r["relevant"]) for r in with_docs),
        ndcg_at_5=fmean(ndcg_at_k(r["ranked"], r["relevant"], K) for r in with_docs),
        acl_leakage_rate=fmean(r["acl_violations"] > 0 for r in rows),
        faithfulness=fmean(r["faithfulness"] for r in answered) if answered else 0.0,
        citation_accuracy=(
            fmean(fmean(c in r["relevant"] for c in r["cited"]) for r in cited) if cited else 0.0
        ),
        abstention_precision=precision,
        abstention_recall=recall,
        answer_accuracy=fmean(r["correct"] for r in rows),
        p95_latency_ms=p95([r["latency_ms"] for r in rows]),
        cost_per_query_usd=fmean(r["cost_usd"] for r in rows),
        tokens_per_query=fmean(r["tokens"] for r in rows),
    )


def run_eval(
    settings: Settings,
    items: Sequence[EvalItem],
    *,
    corpus_dir: Path,
    store_kind: str = "sqlite",
    modes: Sequence[Mode] = MODES,
    threshold: float | None = None,
) -> EvalReport:
    docs = load_corpus(corpus_dir)
    oracle = {(d.meta.tenant_id, d.meta.doc_id): d.meta for d in docs}
    embedder = make_embedder(settings.embedder, settings.fastembed_model)
    generator = make_generator(settings.llm_provider, settings.llm_model)
    threshold = settings.threshold() if threshold is None else threshold
    store = _open_store(settings, store_kind)
    report = EvalReport(
        embedder.name,
        getattr(generator, "model", settings.llm_provider),
        store_kind,
        threshold,
        len(items),
    )
    try:
        ingest(docs, store, embedder, prune=False)  # fresh store
        for mode in modes:
            config = EngineConfig(abstain_threshold=threshold, mode=mode, as_of=EVAL_AS_OF)
            engine = GroundedQAEngine(store, embedder, generator, config)
            rows = []
            for item in items:
                start = time.perf_counter()
                result = engine.run(item.question, item.principal)
                latency_ms = (time.perf_counter() - start) * 1000
                response = result.response
                answer = response.answer or ""
                rows.append(
                    {
                        "mode": mode,
                        "id": item.id,
                        "category": item.category,
                        "expected_status": item.expected_status,
                        "status": response.status,
                        "abstain_reason": response.abstain_reason,
                        "answer": response.answer,
                        "relevant": item.relevant_doc_ids,
                        "ranked": unique_doc_ids(result.ranked)[:K],
                        "cited": [c.doc_id for c in response.citations],
                        "acl_violations": acl_violations(result.ranked, item.principal, oracle),
                        # Re-verify the delivered answer independently of the pipeline's verdict.
                        "faithfulness": verify_answer(answer, result.ranked).faithfulness,
                        "correct": answer_correct(item, response),
                        "latency_ms": latency_ms,
                        "cost_usd": response.usage.cost_usd,
                        "tokens": response.usage.input_tokens + response.usage.output_tokens,
                    }
                )
            report.modes.append(_mode_metrics(mode, rows))
            report.questions.extend(rows)
    finally:
        store.close()
    return report


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


_ROWS: list[tuple[str, str, Any]] = [
    ("Retrieval", "Recall@5", lambda m: f"{m.recall_at_5:.3f}"),
    ("Retrieval", "MRR", lambda m: f"{m.mrr:.3f}"),
    ("Retrieval", "nDCG@5", lambda m: f"{m.ndcg_at_5:.3f}"),
    ("Retrieval", "ACL leakage rate", lambda m: _pct(m.acl_leakage_rate)),
    ("End-to-end", "Answer accuracy", lambda m: _pct(m.answer_accuracy)),
    ("End-to-end", "Grounded faithfulness", lambda m: _pct(m.faithfulness)),
    ("End-to-end", "Citation accuracy", lambda m: _pct(m.citation_accuracy)),
    ("End-to-end", "Abstention precision", lambda m: _pct(m.abstention_precision)),
    ("End-to-end", "Abstention recall", lambda m: _pct(m.abstention_recall)),
    ("End-to-end", "p95 latency (ms)", lambda m: f"{m.p95_latency_ms:.1f}"),
    ("End-to-end", "Cost / query (USD)", lambda m: f"${m.cost_per_query_usd:.4f}"),
    ("End-to-end", "Tokens / query", lambda m: f"{m.tokens_per_query:.0f}"),
]


def render_markdown(report: EvalReport) -> str:
    labels = [MODE_LABELS[m.mode] for m in report.modes]
    lines = [
        f"Embedder `{report.embedder}`, generator `{report.generator}`, store `{report.store}`"
        f", abstain threshold {report.threshold:.3f}, {report.n_questions} questions",
        "",
        "| Stage | Metric | " + " | ".join(labels) + " |",
        "|---|---|" + "---:|" * len(labels),
    ]
    lines += [
        f"| {stage} | {name} | " + " | ".join(fmt(m) for m in report.modes) + " |"
        for stage, name, fmt in _ROWS
    ]
    by_category: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for row in report.questions:
        by_category[(row["category"], row["mode"])].append(row["correct"])
    categories = list(dict.fromkeys(row["category"] for row in report.questions))
    lines += [
        "",
        "Answer accuracy by question category:",
        "",
        "| Category | n | " + " | ".join(labels) + " |",
        "|---|---:|" + "---:|" * len(labels),
    ]
    for category in categories:
        cells = [_pct(fmean(by_category[(category, m.mode)])) for m in report.modes]
        n = len(by_category[(category, report.modes[0].mode)])
        lines.append(f"| {category} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def check_gates(modes: Sequence[ModeMetrics], gates: Mapping[str, float]) -> list[str]:
    """Gates apply to the full pipeline; ACL leakage must be zero in every mode."""
    failures = []
    leak_max = gates.get("acl_leakage_rate_max", 0.0)
    for m in modes:
        if m.acl_leakage_rate > leak_max:
            failures.append(f"{m.mode}: acl_leakage_rate {m.acl_leakage_rate:.3f} > {leak_max}")
    full = next((m for m in modes if m.mode == "full"), None)
    if full is None:
        return [*failures, "full pipeline was not evaluated"]
    for metric in ("recall_at_5", "abstention_precision"):
        floor = gates.get(f"{metric}_min")
        value = getattr(full, metric)
        if floor is not None and (value is None or value < floor):
            failures.append(f"full: {metric} {value} < {floor}")
    return failures
