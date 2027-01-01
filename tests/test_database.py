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
    assert store.add_documents.call_args[0][0][0].page_content == "x | hello world\nhello world"


def test_rerank_keeps_best_k(monkeypatch):
    model = MagicMock()
    model.rerank.return_value = [0.1, 0.9, 0.5]
    monkeypatch.setattr(db, "get_reranker", lambda: model)
    docs = [_page("a"), _page("b"), _page("c")]
    assert [d.page_content for d in db._rerank("q", docs, 2)] == ["b", "c"]


def test_hybrid_refuses_collection_without_keyword_index(monkeypatch):
    client = MagicMock()
    params = client.get_collection.return_value.config.params
    params.vectors.size = db.settings.embedding_dim
    params.sparse_vectors = None
    monkeypatch.setattr(db, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(db.settings, "hybrid_search", True)
    with pytest.raises(RuntimeError, match="keyword index"):
        db.ensure_collection()
