"""Bulk (re)index PDFs into Qdrant using the configured embedding server.

Usage:
    poetry run python -m scripts.reindex data/
    poetry run python -m scripts.reindex data/invoice.pdf

Also used as the entrypoint for the Kubernetes ingest Job (Phase 5), pointed at a
directory synced from Azure Blob storage.
"""

import sys
from pathlib import Path

from src.database import index_document


def reindex_path(path: Path) -> None:
    pdfs = [path] if path.is_file() else sorted(path.glob("*.pdf"))

    if not pdfs:
        print(f"No PDFs found at {path}")
        return

    for pdf in pdfs:
        print(f"Indexing {pdf.name}...")
        try:
            chunk_count = index_document(str(pdf))
            print(f"  OK: {chunk_count} chunks indexed")
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED: {e}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.reindex <path-to-pdf-or-directory>")
        sys.exit(1)

    reindex_path(Path(sys.argv[1]))
