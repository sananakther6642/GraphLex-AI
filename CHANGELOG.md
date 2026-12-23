# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com). Versions follow semantic versioning.

## [Unreleased]

### Added
- Hybrid search (embeddings and BM25 keywords), and an optional cross-encoder reranker that is off by default.
- `--no-filter` option for the eval, which searches every indexed document and names the intended one in each question.
- `GRAPHLEX_GRADER_MODEL` setting, so grading can use a different model from answering.
- `lora/gen_data.py` writes synthetic German and English business documents and LoRA training data from them.
- `lora/train.sh` trains a grader adapter and a German Sie-form tone adapter with mlx-lm. The README has the evaluation results. The tone adapter is not good enough to use.

### Changed
- The default embedding model is now the multilingual `BAAI/bge-m3` (1024-dim), and the default collection is `graphlex_docs_hybrid_1024`. Re-index your PDFs after upgrading.
- The grader prompt now accepts context that only partly answers the question, which cut false refusals.

### Fixed
- Docker images build again. They install with Poetry 2.2.1, which can read `pyproject.toml`.

## [1.0.0] - 2026-12-20

### Added
- vLLM chat and embedding servers behind one config file, Qdrant storage, FastAPI service, Streamlit chat page, MCP server, Docker stack.
- Evaluation set and runner (`make eval`) with keyword scoring.

### Changed
- Summary routing uses real phrases instead of loose words.
- The agent refuses after two failed query rewrites instead of generating anyway.
- Retrieved text is wrapped in tags and marked as untrusted in every prompt.
- Re-indexing a file deletes its old chunks only after the new PDF parses.
