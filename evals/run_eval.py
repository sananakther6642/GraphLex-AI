"""Run the evaluation set against the agent and print a report.

    poetry run python -m evals.run_eval                      # in-process, needs Qdrant + LLM servers
    poetry run python -m evals.run_eval --api http://localhost:8000
    poetry run python -m evals.run_eval --ingest data/       # index the PDFs first
    poetry run python -m evals.run_eval --min-accuracy 0.8   # exit 1 below the threshold

Questions come from evals/questions.jsonl plus every evals/local/*.jsonl (gitignored,
for documents with personal data). A JSON report is written to evals/reports/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from evals.scoring import REFUSAL_PREFIX, Outcome, Question, load_questions, summarize

ROOT = Path(__file__).resolve().parent


def collect_questions(only: list[str] | None) -> list[Question]:
    questions = load_questions(ROOT / "questions.jsonl")
    for extra in sorted((ROOT / "local").glob("*.jsonl")):
        questions += load_questions(extra)
    if only:
        questions = [q for q in questions if any(token in q.id for token in only)]
    return questions


def ask_in_process(question: Question) -> tuple[str, list[str], bool]:
    from src.engine import ask_graphlex

    result = ask_graphlex(question.question, target_file=question.file)
    refused = result.get("relevance") != "yes" or not result.get("generation")
    return result.get("generation") or "", result.get("documents") or [], refused


def make_api_asker(base_url: str):
    import httpx

    client = httpx.Client(base_url=base_url, timeout=180.0)

    def ask(question: Question) -> tuple[str, list[str], bool]:
        resp = client.post("/ask", json={"prompt": question.question, "target_file": question.file})
        resp.raise_for_status()
        data = resp.json()
        refused = bool(data.get("refused")) or data["answer"].startswith(REFUSAL_PREFIX)
        return data["answer"], data.get("sources", []), refused

    return ask


def run(questions: list[Question], ask) -> list[Outcome]:
    outcomes = []
    for q in questions:
        start = time.perf_counter()
        try:
            answer, sources, refused = ask(q)
            outcome = Outcome(q, answer, sources, refused, time.perf_counter() - start)
        except Exception as e:  # noqa: BLE001 - one bad question must not stop the run
            outcome = Outcome(q, "", [], False, time.perf_counter() - start, error=f"{type(e).__name__}: {e}")
        outcomes.append(outcome)
        print(f"  {'PASS' if _passed(outcome) else 'FAIL'}  {q.id}", flush=True)
    return outcomes


def _passed(outcome: Outcome) -> bool:
    from evals.scoring import score

    return bool(score(outcome)["passed"])


def ingest(path: Path, files: set[str]) -> None:
    from src.database import index_document

    for pdf in sorted(path.glob("*.pdf")):
        if pdf.name in files:
            print(f"Indexing {pdf.name}...")
            index_document(str(pdf))


def print_report(summary: dict) -> None:
    def fmt(value):
        return "n/a" if value is None else f"{value:.0%}"

    print("\nResults")
    print(f"  questions            {summary['total']} ({summary['errors']} errors)")
    print(f"  answer accuracy      {fmt(summary['answer_accuracy'])}")
    print(f"  retrieval hit rate   {fmt(summary['retrieval_hit_rate'])}")
    print(f"  false refusal rate   {fmt(summary['false_refusal_rate'])}")
    print(f"  correct refusal rate {fmt(summary['correct_refusal_rate'])}")
    print(f"  latency p50 / p95    {summary['latency_p50_s']}s / {summary['latency_p95_s']}s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", help="Base URL of a running API. Default: call the agent in-process.")
    parser.add_argument("--ingest", type=Path, help="Directory of PDFs to index before running.")
    parser.add_argument("--only", nargs="+", help="Run only questions whose id contains one of these strings.")
    parser.add_argument("--no-filter", action="store_true", help="Search all documents, and ingest every PDF.")
    parser.add_argument("--min-accuracy", type=float, help="Exit 1 if answer accuracy is below this (0 to 1).")
    args = parser.parse_args(argv)

    questions = collect_questions(args.only)
    if not questions:
        print("No questions selected.")
        return 2

    if args.ingest:
        files = {q.file for q in questions if q.file}
        if args.no_filter:
            files = {pdf.name for pdf in args.ingest.glob("*.pdf")}
        ingest(args.ingest, files)
    if args.no_filter:
        questions = [
            replace(q, file=None, question=f"{q.scope}: {q.question}" if q.scope else q.question) for q in questions
        ]

    ask = make_api_asker(args.api) if args.api else ask_in_process
    print(f"Running {len(questions)} questions")
    outcomes = run(questions, ask)

    summary = summarize(outcomes)
    print_report(summary)

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    out = reports / f"eval-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport: {out}")

    accuracy = summary["answer_accuracy"]
    if args.min_accuracy is not None and (accuracy is None or accuracy < args.min_accuracy):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
