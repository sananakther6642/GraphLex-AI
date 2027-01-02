# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com). Versions follow semantic versioning.

## [Unreleased]

### Added
- README steps for running on a Mac with Ollama and the 7B model.
- `GRAPHLEX_CHECK_ANSWER` setting (off by default): a second call refuses answers which only say the information is missing.

### Changed
- When the answer model finds no answer in the retrieved text, the app now shows its normal refusal.
- Eval reports include each question and answer.
- Each indexed chunk starts with its file name and first line, so search tells similar documents apart. Run `make reindex` to update an existing index.
- With no file selected, each answer now comes from one document, which makes the app refuse more unanswerable questions. `GRAPHLEX_ONE_DOCUMENT_PER_ANSWER=false` restores the old behaviour.
- Docker Compose publishes every port to the local machine only, and pins the Qdrant and vLLM versions.
- `CHAT_MODEL` picks the chat model in Docker Compose.

## [1.1.0] - 2026-12-24

### Added
- Answers list the file and page they came from, and the web page can search all documents.
- With no file selected, a question that does not say which document it means gets a list of likely files instead of an answer.
- German evaluation questions.
- Hybrid search (embeddings and BM25 keywords), and an optional cross-encoder reranker that is off by default.
- `--no-filter` option for the eval, which searches every indexed document and names the intended one in each question.
- `GRAPHLEX_GRADER_MODEL` setting, so grading can use a different model from answering.
- `lora/gen_data.py` writes synthetic German and English business documents and LoRA training data from them.
- `lora/train.sh` trains a grader adapter and a German Sie-form tone adapter with mlx-lm. The README has the evaluation results. The tone adapter is not good enough to use.

### Changed
- The default embedding model is now the multilingual `BAAI/bge-m3` (1024-dim), and the default collection is `graphlex_docs_hybrid_1024`. Re-index your PDFs after upgrading.
- The grader prompt now accepts context that only partly answers the question, which cut false refusals.

### Fixed
- The MCP server in Docker is now reachable. Its port is published to the local machine only.
- Docker Compose uses the CPU build of vLLM with flags that current versions accept.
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
