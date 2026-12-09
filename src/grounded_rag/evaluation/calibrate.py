"""Choose the abstention threshold on a held-out calibration set, never on the golden set."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from grounded_rag.config import Settings
from grounded_rag.evaluation.dataset import EvalItem
from grounded_rag.evaluation.runner import run_eval

DEFAULT_GRID = tuple(round(0.20 + 0.025 * i, 3) for i in range(25))  # 0.200 .. 0.800


@dataclass(frozen=True)
class SweepRow:
    threshold: float
    abstention_precision: float | None
    abstention_recall: float
    answer_accuracy: float


def sweep_thresholds(
    settings: Settings,
    items: Sequence[EvalItem],
    *,
    corpus_dir: Path,
    grid: Sequence[float] = DEFAULT_GRID,
) -> list[SweepRow]:
    rows = []
    for threshold in grid:
        report = run_eval(
            settings, items, corpus_dir=corpus_dir, modes=("full",), threshold=threshold
        )
        full = report.modes[0]
        rows.append(
            SweepRow(
                threshold, full.abstention_precision, full.abstention_recall, full.answer_accuracy
            )
        )
    return rows


def recommend(rows: Sequence[SweepRow]) -> SweepRow:
    """Best answer accuracy; ties go to higher abstention precision, then higher threshold."""
    return max(rows, key=lambda r: (r.answer_accuracy, r.abstention_precision or 0.0, r.threshold))
