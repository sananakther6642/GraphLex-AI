"""MCP server exposing GraphLex's retrieval as tools for any MCP client
(Claude Desktop, other agents, etc). A thin facade over src.database / src.engine -
no reimplementation of retrieval logic.

Run over stdio for local MCP client config:
    poetry run python -m src.mcp_server

Run over HTTP (used by the containerized deployment):
    poetry run python -m src.mcp_server --transport streamable-http
"""

import argparse

from mcp.server.fastmcp import FastMCP

from src.config import settings
from src.database import get_qdrant_client, search_knowledge
from src.engine import ask_graphlex

mcp = FastMCP("graphlex-retrieval")


@mcp.tool()
def search_documents(query: str, source_file: str | None = None, k: int = 10) -> list[dict]:
    """Search the indexed document corpus for passages relevant to `query`.

    Optionally restrict to a single `source_file`. Returns up to `k` chunks with
    their source file and page number.
    """
    docs = search_knowledge(query=query, filter_file=source_file, k=k)
    return [
        {
            "content": doc.page_content,
            "source_file": doc.metadata.get("source_file"),
            "page": doc.metadata.get("page_label"),
        }
        for doc in docs
    ]


@mcp.tool()
def list_documents() -> list[str]:
    """List the distinct source filenames currently indexed in the corpus."""
    client = get_qdrant_client()
    if not client.collection_exists(settings.collection_name):
        return []

    seen: set[str] = set()
    next_offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=settings.collection_name,
            with_payload=True,
            with_vectors=False,
            limit=256,
            offset=next_offset,
        )
        for point in points:
            source = (point.payload or {}).get("metadata", {}).get("source_file")
            if source:
                seen.add(source)
        if next_offset is None:
            break

    return sorted(seen)


@mcp.tool()
def ask(question: str, target_file: str | None = None) -> str:
    """Ask GraphLex's full agent (retrieve, grade, generate) a question and get an answer."""
    result = ask_graphlex(question, target_file=target_file)
    if result.get("relevance") != "yes" or not result.get("generation"):
        return "No relevant information found in the indexed documents."
    return result.get("generation", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http"])
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
