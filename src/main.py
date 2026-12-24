import logging
import tempfile
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.config import settings
from src.database import get_qdrant_client, index_document, list_documents
from src.engine import ask_graphlex

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

app = FastAPI(title="GraphLex AI Production API")


class QueryRequest(BaseModel):
    prompt: str
    target_file: str | None = None


@app.get("/health")
async def health():
    """Liveness probe. Never touches dependencies - a dependency blip must not restart this pod."""
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """Readiness probe. Checks Qdrant and the vLLM chat server are reachable."""
    try:
        get_qdrant_client().get_collections()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Qdrant not reachable: {e}") from e

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.llm_base_url}/models")
            resp.raise_for_status()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"LLM server not reachable: {e}") from e

    return {"status": "ready"}


@app.get("/documents")
def documents():
    return {"documents": list_documents()}


@app.post("/ask")
def ask(request: QueryRequest):
    """
    The Production Entry Point:
    Retrieves, Grades, and Generates using the LangGraph loop.
    """
    try:
        result = ask_graphlex(request.prompt, target_file=request.target_file)

        if choices := result.get("choices"):
            return {
                "answer": "Which document do you mean? Possible matches: " + ", ".join(choices),
                "sources": [],
                "citations": [],
                "choices": choices,
                "refused": True,
            }

        if result.get("relevance") != "yes" or not result.get("generation"):
            return {
                "answer": "I'm sorry, but I couldn't find any relevant information in the internal documents to answer this safely.",
                "sources": [],
                "citations": [],
                "choices": [],
                "refused": True,
            }

        return {
            "answer": result["generation"],
            "sources": result["documents"],
            "citations": result.get("citations", []),
            "choices": [],
            "refused": False,
        }
    except Exception as e:
        logger.exception("Error handling /ask")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/ingest")
def ingest(file: UploadFile = File(...)):  # noqa: B008
    """Accept a PDF upload, persist it, and index it into Qdrant."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(file.file.read())

        chunk_count = index_document(str(tmp_path), display_name=file.filename)
        return {"filename": file.filename, "chunks_indexed": chunk_count}
    except Exception as e:
        logger.exception("Error handling /ingest")
        raise HTTPException(status_code=500, detail=str(e)) from e
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
