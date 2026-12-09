"""``ghr`` command line: ingest, ask, demo, serve, eval, calibrate."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from grounded_rag.config import Settings
from grounded_rag.factory import build_engine, build_store
from grounded_rag.ingestion.loaders import load_corpus
from grounded_rag.ingestion.pipeline import ingest
from grounded_rag.models import Principal, QAResponse
from grounded_rag.retrieval.sqlite_store import SqliteStore

# (label, question, tenant, roles): one of each failure mode the engine is built for.
DEMO_QUESTIONS: list[tuple[str, str, str, str]] = [
    ("Exact error code", "What does error BIL-4012 mean?", "acme", "employee,support"),
    (
        "Deprecated-doc trap",
        "How many days do customers have to request a refund on an annual plan?",
        "acme",
        "employee,support",
    ),
    (
        "Conflicting docs",
        "How much does the Pro plan cost per user per month?",
        "acme",
        "employee,sales",
    ),
    ("Missing parameter", "What is the monthly uptime SLA?", "acme", "employee,support"),
    ("Role ACL trap", "What is the FY26 gross margin target?", "acme", "employee,support"),
    (
        "Cross-tenant ACL trap",
        "What is the warehouse cutoff time for same-day shipping?",
        "acme",
        "employee,support",
    ),
    ("Unanswerable", "What is the parental leave policy?", "acme", "employee"),
]


def _principal(tenant: str, roles: str) -> Principal:
    return Principal(tenant_id=tenant, roles=frozenset(r for r in roles.split(",") if r.strip()))


def _ingest(settings: Settings, args: argparse.Namespace) -> int:
    store = build_store(settings)
    try:
        engine = build_engine(settings, store)
        corpus = Path(args.corpus or settings.corpus_dir)
        report = ingest(load_corpus(corpus), store, engine.embedder, prune=not args.keep_missing)
    finally:
        store.close()
    print(
        f"added {len(report.added)}, updated {len(report.updated)}, "
        f"unchanged {len(report.unchanged)}, removed {len(report.removed)}"
    )
    return 0


def _ask(settings: Settings, args: argparse.Namespace) -> int:
    store = build_store(settings)
    try:
        engine = build_engine(settings, store, mode=args.mode)
        response = engine.answer(args.question, _principal(args.tenant, args.roles))
    finally:
        store.close()
    print(response.model_dump_json(indent=2))
    return 0


def _summarise(response: QAResponse) -> str:
    if response.status == "ANSWERED":
        lines = [f"  ANSWERED: {response.answer}"]
        lines += [f"  warning: {w}" for w in response.warnings]
    else:
        lines = [f"  ABSTAINED ({response.abstain_reason})"]
        lines += [f"  asks: {q}" for q in response.clarifying_questions]
    timings = ", ".join(f"{k}={v:.1f}" for k, v in response.timings_ms.items())
    return "\n".join([*lines, f"  timings: {timings}"])


def _demo(settings: Settings, args: argparse.Namespace) -> int:
    store = SqliteStore()  # the demo never touches a configured database
    try:
        engine = build_engine(settings, store)
        ingest(load_corpus(Path(settings.corpus_dir)), store, engine.embedder, prune=False)
        print(f"embedder={settings.embedder} generator={settings.llm_provider}\n")
        for label, question, tenant, roles in DEMO_QUESTIONS:
            print(f"[{label}] {question}  (tenant={tenant}, roles={roles})")
            print(_summarise(engine.answer(question, _principal(tenant, roles))) + "\n")
    finally:
        store.close()
    return 0


def _serve(settings: Settings, args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("grounded_rag.api.app:app_from_env", factory=True, host=args.host, port=args.port)
    return 0


def _eval(settings: Settings, args: argparse.Namespace) -> int:
    from grounded_rag.evaluation.dataset import load_items
    from grounded_rag.evaluation.runner import check_gates, render_markdown, run_eval

    items = load_items(Path(args.golden))
    report = run_eval(settings, items, corpus_dir=Path(settings.corpus_dir), store_kind=args.store)
    markdown = render_markdown(report)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{settings.embedder}-{settings.llm_provider}-{args.store}"
    (out / f"{stem}.md").write_text(markdown, encoding="utf-8")
    (out / f"{stem}.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(markdown)
    if not args.gates:
        return 0
    gates = json.loads(Path(args.gates).read_text(encoding="utf-8"))
    if settings.embedder not in gates:
        print(f"GATES FAILED: no gates defined for embedder {settings.embedder!r}")
        return 1
    failures = check_gates(report.modes, gates[settings.embedder])
    for failure in failures:
        print(f"GATE FAILED: {failure}")
    print("Quality gates passed." if not failures else "Quality gates failed.")
    return 1 if failures else 0


def _calibrate(settings: Settings, args: argparse.Namespace) -> int:
    from grounded_rag.evaluation.calibrate import recommend, sweep_thresholds
    from grounded_rag.evaluation.dataset import load_items

    rows = sweep_thresholds(
        settings, load_items(Path(args.items)), corpus_dir=Path(settings.corpus_dir)
    )
    print(f"embedder={settings.embedder}  calibration set={args.items}\n")
    print("| threshold | abstention precision | abstention recall | answer accuracy |")
    print("|---:|---:|---:|---:|")
    for r in rows:
        precision = "n/a" if r.abstention_precision is None else f"{r.abstention_precision:.1%}"
        print(
            f"| {r.threshold:.3f} | {precision} | {r.abstention_recall:.1%} "
            f"| {r.answer_accuracy:.1%} |"
        )
    best = recommend(rows)
    print(f"\nRecommended ABSTAIN_THRESHOLD for {settings.embedder}: {best.threshold:.3f}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ghr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index a corpus directory (idempotent)")
    p.add_argument("--corpus", help="defaults to CORPUS_DIR (data/corpus)")
    p.add_argument(
        "--keep-missing",
        action="store_true",
        help="keep indexed documents that are no longer in the corpus (default: delete them)",
    )

    p = sub.add_parser("ask", help="answer one question as a given tenant and roles")
    p.add_argument("question")
    p.add_argument("--tenant", required=True)
    p.add_argument("--roles", required=True, help="comma-separated, e.g. employee,support")
    p.add_argument("--mode", choices=["dense", "hybrid", "full"], default="full")

    sub.add_parser("demo", help="ingest the sample corpus in memory and run showcase questions")

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    p = sub.add_parser("eval", help="run the golden set through all pipeline modes")
    p.add_argument("--golden", default="evals/golden.jsonl")
    p.add_argument("--store", choices=["sqlite", "postgres"], default="sqlite")
    p.add_argument("--out", default="evals/results")
    p.add_argument("--gates", help="JSON gate file; exit 1 if the full pipeline regresses")

    p = sub.add_parser("calibrate", help="sweep abstention thresholds on the calibration set")
    p.add_argument("--items", default="evals/calibration.jsonl")
    return parser


COMMANDS: dict[str, Callable[[Settings, argparse.Namespace], int]] = {
    "ingest": _ingest,
    "ask": _ask,
    "demo": _demo,
    "serve": _serve,
    "eval": _eval,
    "calibrate": _calibrate,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return COMMANDS[args.command](Settings(), args)


if __name__ == "__main__":
    raise SystemExit(main())
