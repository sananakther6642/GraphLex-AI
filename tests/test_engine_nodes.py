"""Regression lock for the main.py state-seeding bug: summary_node must not KeyError
when target_file is absent, and the full graph must run end-to-end via ask_graphlex."""

from src.config import settings
from src.engine import (
    decide_to_generate,
    generate_node,
    grade_node,
    route_intent,
    summary_node,
)


def test_route_intent_summary_trigger():
    assert route_intent({"question": "give me a summary of this"}) == "summary"


import pytest


@pytest.mark.parametrize(
    "question",
    [
        "What is the payment about to expire?",
        "Is the general liability clause covered?",
        "What is the invoice number?",
        "Who is the author of the report?",
    ],
)
def test_route_intent_no_false_positive_on_loose_words(question):
    assert route_intent({"question": question}) == "retrieve"


@pytest.mark.parametrize(
    "question", ["Summarize this", "Give me an overview", "What is this document about?", "what is this about"]
)
def test_route_intent_summary_phrases(question):
    assert route_intent({"question": question}) == "summary"


def test_summary_node_no_docs_refuses(fake_search_knowledge, fake_llm):
    fake_search_knowledge([])
    fake_llm([])
    result = summary_node({"question": "summary", "target_file": None})
    assert result["relevance"] == "no"


def test_full_graph_refuses_after_loop_cap(monkeypatch):
    import src.engine as engine_module

    monkeypatch.setattr(engine_module, "search_knowledge", lambda *a, **k: [])
    llm_calls = iter(["rewritten one", "rewritten two"])
    monkeypatch.setattr(engine_module, "get_llm", lambda: _QueueLLM(llm_calls))

    result = engine_module.graphlex_agent.invoke(
        {"question": "q", "target_file": None, "documents": [], "relevance": "", "loop_count": 0}
    )
    assert result["relevance"] == "no"
    assert result.get("generation") in (None, "")
    assert result["loop_count"] == 2


def test_route_intent_retrieve_default():
    assert route_intent({"question": "what is the invoice number?"}) == "retrieve"


def test_summary_node_no_target_file(fake_search_knowledge, fake_llm, fake_doc):
    fake_search_knowledge([fake_doc("some content")])
    fake_llm(["This document is about an invoice."])

    result = summary_node({"question": "summary please", "target_file": None})

    assert result["relevance"] == "yes"
    assert result["generation"] == "This document is about an invoice."


def test_grade_node_no_documents_returns_no():
    result = grade_node({"documents": [], "question": "anything"})
    assert result["relevance"] == "no"


def test_grade_node_relevant(fake_llm):
    fake_llm(["yes"])
    result = grade_node({"documents": ["some context"], "question": "what is X?"})
    assert result["relevance"] == "yes"


def test_generate_node_produces_answer(fake_llm):
    fake_llm(["The answer is 42."])
    result = generate_node({"documents": ["context here"], "question": "what is the answer?"})
    assert result["generation"] == "The answer is 42."


def test_generate_node_turns_not_found_into_refusal(fake_llm):
    fake_llm(["**NOT_FOUND**"])
    result = generate_node({"documents": ["context here"], "question": "what is the IBAN?"})
    assert result == {"generation": "", "relevance": "no"}


def test_generate_node_check_refuses_answer_that_says_missing(fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "check_answer", True)
    fake_llm(["The invoice lists no IBAN.", "No."])
    result = generate_node({"documents": ["context here"], "question": "what is the IBAN?"})
    assert result == {"generation": "", "relevance": "no"}


def test_decide_to_generate_relevant():
    assert decide_to_generate({"relevance": "yes", "loop_count": 0}) == "generate"


def test_decide_to_generate_loop_cap_refuses():
    assert decide_to_generate({"relevance": "no", "loop_count": 2}) == "refuse"


def test_decide_to_generate_rewrite():
    assert decide_to_generate({"relevance": "no", "loop_count": 0}) == "rewrite"


def test_full_graph_retrieve_path(monkeypatch, fake_doc):
    """End-to-end: retrieve -> reasoning -> generate, with no KeyError on missing target_file."""
    import src.engine as engine_module

    monkeypatch.setattr(engine_module, "search_knowledge", lambda *a, **k: [fake_doc("invoice #123")])
    responses = iter(["yes", "The invoice number is 123."])
    monkeypatch.setattr(engine_module, "get_llm", lambda: _QueueLLM(responses))

    result = engine_module.graphlex_agent.invoke(
        {
            "question": "what is the invoice number?",
            "target_file": None,
            "documents": [],
            "relevance": "",
            "loop_count": 0,
        }
    )

    assert result["relevance"] == "yes"
    assert result["generation"] == "The invoice number is 123."


def test_full_graph_summary_path_no_target_file(monkeypatch, fake_doc):
    """Regression: summary path must not KeyError when target_file is absent from input state."""
    import src.engine as engine_module

    monkeypatch.setattr(engine_module, "search_knowledge", lambda *a, **k: [fake_doc("doc content")])
    monkeypatch.setattr(engine_module, "get_llm", lambda: _QueueLLM(iter(["This is a summary."])))

    result = engine_module.graphlex_agent.invoke(
        {
            "question": "give me a summary",
            "target_file": None,
            "documents": [],
            "relevance": "",
            "loop_count": 0,
        }
    )

    assert result["generation"] == "This is a summary."


class _QueueLLM:
    def __init__(self, responses):
        self._responses = responses

    def invoke(self, prompt):
        from tests.conftest import FakeMessage

        return FakeMessage(next(self._responses))


def test_grader_model_overrides_llm_model(monkeypatch):
    import src.engine as engine_module

    bound = {}

    class _Bindable(_QueueLLM):
        def bind(self, **kwargs):
            bound.update(kwargs)
            return self

    monkeypatch.setattr(engine_module.settings, "grader_model", "grader-lora")
    monkeypatch.setattr(engine_module, "get_llm", lambda: _Bindable(iter(["yes"])))
    engine_module.grade_node({"question": "q", "documents": ["d"]})
    assert bound == {"model": "grader-lora"}


def test_unclear_question_without_file_asks_which_document(monkeypatch, fake_llm, fake_search_knowledge, fake_doc):
    import src.engine as engine_module

    monkeypatch.setattr(engine_module, "list_documents", lambda: ["a.pdf", "b.pdf"])
    fake_search_knowledge([fake_doc("x", "a.pdf"), fake_doc("y", "b.pdf"), fake_doc("z", "a.pdf")])
    fake_llm(["unclear"])

    result = engine_module.ask_graphlex("What is the total?")

    assert result["choices"] == ["a.pdf", "b.pdf"] and result["relevance"] == "unclear"


def test_selected_file_skips_the_which_document_check(monkeypatch, fake_llm, fake_search_knowledge, fake_doc):
    import src.engine as engine_module

    monkeypatch.setattr(engine_module, "list_documents", lambda: ["a.pdf", "b.pdf"])
    fake_search_knowledge([fake_doc("total 5", "a.pdf", 3)])
    fake_llm(["yes", "5"])

    result = engine_module.ask_graphlex("What is the total?", target_file="a.pdf")

    assert result["generation"] == "5" and result["citations"] == [{"file": "a.pdf", "page": 3}]


def test_clear_question_is_answered_from_the_top_hit_document(monkeypatch, fake_llm, fake_search_knowledge, fake_doc):
    import src.engine as engine_module

    monkeypatch.setattr(engine_module, "list_documents", lambda: ["a.pdf", "b.pdf"])
    fake_search_knowledge([fake_doc("y", "b.pdf"), fake_doc("x", "a.pdf")])
    fake_llm(["clear"])

    assert engine_module.choose_document("What does the Bravo invoice total?") == ("b.pdf", [])
