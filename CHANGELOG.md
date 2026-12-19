# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com). Versions follow semantic versioning.

## [Unreleased]

## [1.0.0] - 2026-12-20

### Added
- vLLM chat and embedding servers behind one config file, Qdrant storage, FastAPI service, Streamlit chat page, MCP server, Docker stack.
- Evaluation set and runner (`make eval`) with keyword scoring.

### Changed
- Summary routing uses real phrases instead of loose words.
- The agent refuses after two failed query rewrites instead of generating anyway.
- Retrieved text is wrapped in tags and marked as untrusted in every prompt.
- Re-indexing a file deletes its old chunks only after the new PDF parses.
