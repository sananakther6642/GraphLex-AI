import json

import pytest

from evals.scoring import (
    Outcome,
    Question,
    load_questions,
    matches,
    percentile,
    score,
    summarize,
)


def _q(**kw):
    base = {"id": "q1", "file": "f.pdf", "question": "?", "kind": "factual"}
    return Question(**{**base, **kw})


def _o(q, answer="", sources=(), refused=False, seconds=1.0, error=None):
    return Outcome(q, answer, list(sources), refused, seconds, error)


def test_matches_requires_every_group_and_any_alternative():
    spec = [["fast", "quick"], ["gradient"]]
    assert matches("Quick to compute, and so is the Gradient", spec)
    assert not matches("fast but nothing else", spec)


def test_matches_empty_spec_is_true():
    assert matches("anything", [])


def test_correct_answer_passes():
    q = _q(evidence=[["bully"]], answer=[["highest"]])
    s = score(_o(q, "The server with the highest ID.", ["uses the bully algorithm"]))
    assert s["passed"] and s["retrieval_hit"] and s["answer_correct"]
    assert "answer" in s


def test_refusing_an_answerable_question_fails_and_counts_as_false_refusal():
    q = _q(answer=[["x"]])
    s = score(_o(q, "x", refused=True))
    assert not s["passed"] and s["false_refusal"]


def test_wrong_answer_fails_but_retrieval_can_still_hit():
    q = _q(evidence=[["bully"]], answer=[["highest"]])
    s = score(_o(q, "the lowest", ["bully algorithm"]))
    assert s["retrieval_hit"] and not s["answer_correct"]


def test_unanswerable_passes_only_when_refused():
    q = _q(kind="unanswerable")
    assert score(_o(q, refused=True))["passed"]
    assert not score(_o(q, "made-up answer", refused=False))["passed"]


def test_error_outcome_fails_and_is_excluded_from_rates():
    ok = _o(_q(id="a", answer=[["x"]]), "x")
    bad = _o(_q(id="b"), error="boom")
    summary = summarize([ok, bad])
    assert summary["errors"] == 1
    assert summary["answer_accuracy"] == 1.0


def test_summarize_rates():
    outcomes = [
        _o(_q(id="a", evidence=[["e"]], answer=[["x"]]), "x", ["e"], seconds=1),
        _o(_q(id="b", evidence=[["e"]], answer=[["x"]]), "nope", ["zzz"], seconds=3),
        _o(_q(id="c", kind="unanswerable"), refused=True, seconds=2),
        _o(_q(id="d", kind="unanswerable"), "guess", seconds=2),
    ]
    s = summarize(outcomes)
    assert s["answer_accuracy"] == 0.5
    assert s["retrieval_hit_rate"] == 0.5
    assert s["correct_refusal_rate"] == 0.5
    assert s["false_refusal_rate"] == 0.0


def test_summarize_empty_has_none_rates():
    assert summarize([])["answer_accuracy"] is None


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 95) == 4
    assert percentile([], 50) == 0.0


def test_load_questions_skips_comments_and_rejects_duplicates(tmp_path):
    f = tmp_path / "q.jsonl"
    line = json.dumps({"id": "a", "file": None, "question": "?"})
    f.write_text(f"# comment\n\n{line}\n", encoding="utf-8")
    assert [q.id for q in load_questions(f)] == ["a"]

    f.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(f)


def test_load_questions_reports_bad_line(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text('{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="q.jsonl:1"):
        load_questions(f)
