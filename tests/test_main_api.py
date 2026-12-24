import io

from fastapi.testclient import TestClient

from src import main

client = TestClient(main.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_answer(monkeypatch):
    monkeypatch.setattr(
        main, "ask_graphlex", lambda q, target_file=None: {"relevance": "yes", "generation": "42", "documents": ["d"]}
    )
    body = client.post("/ask", json={"prompt": "q"}).json()
    assert body == {"answer": "42", "sources": ["d"], "citations": [], "choices": [], "refused": False}


def test_ask_refusal(monkeypatch):
    monkeypatch.setattr(
        main, "ask_graphlex", lambda q, target_file=None: {"relevance": "no", "documents": ["x"]}
    )
    body = client.post("/ask", json={"prompt": "q"}).json()
    assert body["refused"] is True and body["sources"] == []


def test_ingest_rejects_non_pdf():
    resp = client.post("/ingest", files={"file": ("a.txt", io.BytesIO(b"x"), "text/plain")})
    assert resp.status_code == 400


def test_ingest_cleans_up_temp_file_on_error(monkeypatch):
    seen = {}

    def boom(path, display_name=None):
        seen["path"] = path
        raise RuntimeError("bad pdf")

    monkeypatch.setattr(main, "index_document", boom)
    resp = client.post("/ingest", files={"file": ("a.pdf", io.BytesIO(b"x"), "application/pdf")})
    assert resp.status_code == 500
    import os

    assert not os.path.exists(seen["path"])


def test_ingest_success(monkeypatch):
    monkeypatch.setattr(main, "index_document", lambda path, display_name=None: 3)
    resp = client.post("/ingest", files={"file": ("a.pdf", io.BytesIO(b"x"), "application/pdf")})
    assert resp.json() == {"filename": "a.pdf", "chunks_indexed": 3}
