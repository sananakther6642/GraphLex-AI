from unittest.mock import MagicMock

import pytest

import src.database as db


def _page(text):
    d = MagicMock()
    d.page_content = text
    d.metadata = {}
    return d


def test_index_document_deletes_only_after_parsing(monkeypatch):
    calls = []
    monkeypatch.setattr(db, "ensure_collection", lambda: None)
    monkeypatch.setattr(db, "_delete_existing_chunks", lambda name: calls.append("delete"))
    loader = MagicMock()
    loader.load.side_effect = ValueError("corrupt")
    monkeypatch.setattr(db, "PyPDFLoader", lambda path: loader)

    with pytest.raises(ValueError):
        db.index_document("x.pdf")
    assert calls == []


def test_index_document_returns_chunk_count(monkeypatch):
    store = MagicMock()
    monkeypatch.setattr(db, "ensure_collection", lambda: None)
    monkeypatch.setattr(db, "_delete_existing_chunks", lambda name: None)
    monkeypatch.setattr(db, "get_vector_store", lambda: store)
    loader = MagicMock()
    loader.load.return_value = [_page("hello world")]
    monkeypatch.setattr(db, "PyPDFLoader", lambda path: loader)

    class _Splitter:
        def __init__(self, **kw): ...
        def split_documents(self, docs):
            return docs

    monkeypatch.setattr(db, "RecursiveCharacterTextSplitter", _Splitter)
    assert db.index_document("x.pdf", display_name="x.pdf") == 1
    store.add_documents.assert_called_once()


def test_process_document_yields_error_string(monkeypatch):
    monkeypatch.setattr(db, "index_document", MagicMock(side_effect=RuntimeError("nope")))
    assert list(db.process_document("x.pdf")) == [(0, "nope")]
