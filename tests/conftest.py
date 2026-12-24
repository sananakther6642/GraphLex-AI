from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def single_document(monkeypatch):
    """No Qdrant in tests: behave as if one document is indexed."""
    monkeypatch.setattr("src.engine.list_documents", list)


class FakeMessage:
    def __init__(self, content: str):
        self.content = content


class FakeLLM:
    """Deterministic stand-in for get_llm(). Returns queued responses in order."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[str] = []

    def invoke(self, prompt: str) -> FakeMessage:
        self.calls.append(prompt)
        content = self._responses.pop(0) if self._responses else ""
        return FakeMessage(content)


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch src.engine.get_llm to return a FakeLLM with the given queued responses."""

    def _install(responses: list[str]) -> FakeLLM:
        llm = FakeLLM(responses)
        monkeypatch.setattr("src.engine.get_llm", lambda: llm)
        return llm

    return _install


@pytest.fixture
def fake_search_knowledge(monkeypatch):
    """Patch src.engine.search_knowledge to return canned Documents."""

    def _install(docs: list):
        monkeypatch.setattr("src.engine.search_knowledge", lambda *a, **k: docs)

    return _install


@pytest.fixture
def fake_doc():
    def _make(page_content: str, source_file: str = "test.pdf", page_label: int = 1):
        doc = MagicMock()
        doc.page_content = page_content
        doc.metadata = {"source_file": source_file, "page_label": page_label}
        return doc

    return _make
