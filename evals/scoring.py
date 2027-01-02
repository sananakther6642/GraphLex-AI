"""Pure scoring helpers for the evaluation set. No network, no models.

A keyword spec is a list of groups. Every group must match, and a group matches when any
of its alternatives appears in the text (case-insensitive). So
[["fast", "quick"], ["gradient"]] means (fast OR quick) AND gradient.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

REFUSAL_PREFIX = "I'm sorry, but I couldn't find any relevant information"


@dataclass
class Question:
    id: str
    file: str | None
    question: str
    kind: str = "factual"  # factual | summary | unanswerable
    evidence: list[list[str]] = field(default_factory=list)
    answer: list[list[str]] = field(default_factory=list)
    scope: str = ""  # names the document, used when the search is not filtered to it

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


@dataclass
class Outcome:
    question: Question
    answer: str
    sources: list[str]
    refused: bool
    seconds: float
    error: str | None = None


def matches(text: str, spec: list[list[str]]) -> bool:
    """True when every group in spec has at least one alternative present in text."""
    lowered = text.lower()
    return all(any(alt.lower() in lowered for alt in group) for group in spec)


def load_questions(path: Path) -> list[Question]:
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            questions.append(Question(**json.loads(line)))
        except (TypeError, json.JSONDecodeError) as e:
            raise ValueError(f"{path}:{line_no}: bad question line: {e}") from e
    ids = [q.id for q in questions]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"{path}: duplicate question ids: {sorted(dupes)}")
    return questions


def score(outcome: Outcome) -> dict:
    """Per-question verdicts."""
    q = outcome.question
    if outcome.error:
        return {"id": q.id, "kind": q.kind, "error": outcome.error, "passed": False}

    said = {"question": q.question, "answer": outcome.answer}
    if not q.answerable:
        return {"id": q.id, "kind": q.kind, "correct_refusal": outcome.refused, "passed": outcome.refused, **said}

    retrieval_hit = matches("\n".join(outcome.sources), q.evidence) if q.evidence else None
    answer_ok = (not outcome.refused) and (matches(outcome.answer, q.answer) if q.answer else True)
    return {
        "id": q.id,
        "kind": q.kind,
        "retrieval_hit": retrieval_hit,
        "answer_correct": answer_ok,
        "false_refusal": outcome.refused,
        "passed": answer_ok,
        **said,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[rank]


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def summarize(outcomes: list[Outcome]) -> dict:
    scored = [score(o) for o in outcomes]
    answerable = [s for s in scored if s["kind"] != "unanswerable" and "error" not in s]
    unanswerable = [s for s in scored if s["kind"] == "unanswerable" and "error" not in s]
    with_evidence = [s for s in answerable if s["retrieval_hit"] is not None]
    times = [o.seconds for o in outcomes if not o.error]

    return {
        "total": len(outcomes),
        "errors": sum(1 for s in scored if "error" in s),
        "answer_accuracy": _rate(sum(s["answer_correct"] for s in answerable), len(answerable)),
        "retrieval_hit_rate": _rate(sum(s["retrieval_hit"] for s in with_evidence), len(with_evidence)),
        "false_refusal_rate": _rate(sum(s["false_refusal"] for s in answerable), len(answerable)),
        "correct_refusal_rate": _rate(sum(s["correct_refusal"] for s in unanswerable), len(unanswerable)),
        "latency_p50_s": round(percentile(times, 50), 2),
        "latency_p95_s": round(percentile(times, 95), 2),
        "per_question": scored,
    }
