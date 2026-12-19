from pathlib import Path

import pytest

from evals import run_eval
from evals.scoring import Question, load_questions, matches

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def test_run_scores_each_question_and_survives_errors():
    questions = [
        Question(id="ok", file=None, question="q", answer=[["yes"]]),
        Question(id="boom", file=None, question="q"),
        Question(id="refuse", file=None, question="q", kind="unanswerable"),
    ]

    def fake_ask(q):
        if q.id == "boom":
            raise RuntimeError("server down")
        if q.id == "refuse":
            return "", [], True
        return "yes it is", ["src"], False

    outcomes = run_eval.run(questions, fake_ask)
    assert [o.error is None for o in outcomes] == [True, False, True]
    assert "RuntimeError" in outcomes[1].error


def test_main_exit_code_follows_min_accuracy(monkeypatch, tmp_path):
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    (tmp_path / "questions.jsonl").write_text(
        '{"id": "a", "file": null, "question": "q", "answer": [["yes"]]}\n', encoding="utf-8"
    )
    monkeypatch.setattr(run_eval, "ask_in_process", lambda q: ("no", [], False))

    assert run_eval.main(["--min-accuracy", "0.5"]) == 1
    monkeypatch.setattr(run_eval, "ask_in_process", lambda q: ("yes", [], False))
    assert run_eval.main(["--min-accuracy", "0.5"]) == 0
    assert list((tmp_path / "reports").glob("eval-*.json"))


def test_main_with_no_matching_questions_returns_2(monkeypatch, tmp_path):
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    (tmp_path / "questions.jsonl").write_text("", encoding="utf-8")
    assert run_eval.main([]) == 2


def test_shipped_questions_are_well_formed():
    questions = load_questions(ROOT / "evals" / "questions.jsonl")
    assert len(questions) >= 20
    assert any(q.kind == "unanswerable" for q in questions)
    for q in questions:
        if q.answerable:
            assert q.evidence and q.answer, q.id


@pytest.mark.skipif(not DATA.exists(), reason="local data/ folder not present")
def test_evidence_keywords_exist_in_the_source_pdfs():
    """Guards against typos in expected evidence: the keywords must occur in the real PDF text."""
    from pypdf import PdfReader

    texts = {}
    for q in load_questions(ROOT / "evals" / "questions.jsonl"):
        if not q.answerable or not (DATA / q.file).exists():
            continue
        if q.file not in texts:
            texts[q.file] = " ".join(p.extract_text() or "" for p in PdfReader(DATA / q.file).pages)
        assert matches(texts[q.file], q.evidence), f"{q.id}: evidence not found in {q.file}"
