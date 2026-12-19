# GraphLex AI roadmap

Self-hosted PDF question answering on vLLM, Qdrant and LangGraph. The README describes what exists today. This file tracks what is left.

## Done

- [x] Poetry project, Docker Compose stack (Qdrant, vLLM chat, vLLM embed, API, UI, MCP server)
- [x] PDF ingestion with per-file replace on re-index
- [x] LangGraph agent: route, retrieve, grade, rewrite, generate, with a refusal path
- [x] FastAPI endpoints: `/ask`, `/ingest`, `/health`, `/ready`
- [x] Streamlit chat UI
- [x] MCP server: `search_documents`, `list_documents`, `ask`
- [x] Optional Langfuse tracing
- [x] Unit tests with mocked LLM and Qdrant

## Open

- [ ] Hybrid search (dense plus sparse) for compound words and exact terms
- [ ] German prompts and a language-aware chunking check
- [ ] Retrieval evaluation (RAGAS or a small hand-made question set)
- [ ] Kubernetes manifests under `k8s/` and a runbook under `docs/`
- [ ] Source file and page numbers shown in the UI citations
