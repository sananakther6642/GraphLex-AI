# GraphLex AI

GraphLex AI is a self-hosted document assistant for PDF ingestion, retrieval, and question answering. It serves inference via **vLLM** (OpenAI-compatible, PagedAttention + continuous batching), stores vectors in **Qdrant**, and runs the agent workflow on **LangGraph**. Retrieval is also exposed as an **MCP server** so any MCP client can query the indexed corpus. Designed to run locally via Docker Compose and to deploy to **Azure Kubernetes Service**.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|HTTP| API[FastAPI Agent]
    API -->|LangGraph| Qdrant[(Qdrant)]
    API -->|OpenAI-compatible| VLLMChat[vLLM chat server]
    API -->|OpenAI-compatible| VLLMEmbed[vLLM embed server]
    MCP[MCP Server] --> Qdrant
    MCP --> VLLMEmbed
    MCP -->|HTTP| API
    API -.trace.-> Langfuse[(Langfuse Cloud)]
```

## The migration in one diff

Swapping local Ollama for a self-hosted vLLM OpenAI-compatible server is a one-function change, made possible by routing all LLM/embedding construction through `src/config.py`:

```python
# src/engine.py
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,   # -> vLLM's /v1 endpoint
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
    )
```

## Tech Stack

- Python 3.12, Poetry
- LangChain / LangGraph
- vLLM (OpenAI-compatible chat + embedding servers)
- Qdrant
- Streamlit
- MCP (Model Context Protocol)
- Langfuse Cloud (tracing)
- Docker Compose (local), Azure Kubernetes Service (production)

## Project Layout

```text
GraphLex AI/
├── docker-compose.yml
├── Dockerfile / Dockerfile.ui / Dockerfile.mcp
├── Makefile
├── pyproject.toml
├── src/
│   ├── config.py         # pydantic-settings, single source of truth for all env config
│   ├── database.py        # Qdrant + embeddings
│   ├── engine.py           # LangGraph agent + vLLM chat client
│   ├── main.py              # FastAPI: /ask, /ingest, /health, /ready
│   ├── ui.py                 # Streamlit, calls the API over HTTP
│   ├── mcp_server.py          # MCP tools over retrieval
│   └── observability.py        # Langfuse callback
├── scripts/
│   └── reindex.py               # bulk (re)index PDFs
├── evals/
│   ├── questions.jsonl          # evaluation questions
│   ├── scoring.py               # keyword scoring and metrics
│   └── run_eval.py              # runner (in-process or against the API)
└── tests/
    ├── conftest.py
    ├── test_engine_nodes.py
    ├── test_graph_topology.py
    ├── test_main_api.py
    └── test_database.py
```

## Local Development

```bash
poetry install
cp .env.example .env   # adjust if not using docker-compose defaults
```

Bring up the full stack (Qdrant, vLLM chat, vLLM embed, agent, UI, MCP server):

```bash
make up
# or: docker compose up -d --build
```

- UI: http://localhost:8501
- Agent API: http://localhost:8000 (`/ask`, `/ingest`, `/health`, `/ready`)
- vLLM chat: http://localhost:8001/v1
- vLLM embed: http://localhost:8002/v1
- MCP server: http://localhost:8100

None of these has a login, so Docker publishes them to your own machine only. The first start needs about 12 GB of memory for Docker.

The stack answers with `Qwen2.5-1.5B-Instruct`, which runs on CPU but scored low in our evaluation. With enough memory or a GPU, pick a larger model with `CHAT_MODEL=Qwen/Qwen2.5-7B-Instruct make up`.

### On a Mac with Ollama and the 7B model

Use this for real work. Docker on a Mac cannot use the GPU, and Ollama can. We tested it on a Mac with 24 GB of memory.

```bash
ollama pull qwen2.5:7b-instruct
ollama pull bge-m3
docker compose up -d qdrant
```

Set these lines in `.env`:

```bash
GRAPHLEX_LLM_BASE_URL=http://localhost:11434/v1
GRAPHLEX_LLM_MODEL=qwen2.5:7b-instruct
GRAPHLEX_LLM_TIMEOUT=600
GRAPHLEX_EMBEDDING_BASE_URL=http://localhost:11434/v1
GRAPHLEX_EMBEDDING_MODEL=bge-m3
```

Then run each of these in its own terminal, with the Ollama app (or `ollama serve`) running:

```bash
poetry run python -m uvicorn src.main:app --port 8000
poetry run python -m streamlit run src/ui.py
```

Open http://localhost:8501. `make reindex` adds the PDFs in `data/`.

Run the test suite (no Docker or services required, everything is mocked):

```bash
make test
```

Bulk-index PDFs from `data/`:

```bash
make reindex
```

## MCP Client Setup

To query the indexed corpus from Claude Desktop or another MCP client, run the server over stdio:

```bash
poetry run python -m src.mcp_server
```

Add to your MCP client config (e.g. `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "graphlex": {
      "command": "poetry",
      "args": ["run", "python", "-m", "src.mcp_server"],
      "cwd": "/path/to/graphlex"
    }
  }
}
```

Exposed tools: `search_documents`, `list_documents`, `ask`.

## Embedding Model

Embeddings are served by a second vLLM instance in `--task embed` mode running `BAAI/bge-m3` (1024-dim, multilingual), not the chat model. A chat model used as an embedder (the old setup) produces poor-quality, oversized vectors. The collection name `graphlex_docs_hybrid_1024` is dimension-tagged; `ensure_collection()` refuses to write if the configured dimension doesn't match the live collection.

## Retrieval

Search combines embeddings with BM25 keyword matching in Qdrant, and can use a cross-encoder (`bge-reranker-v2-m3-int8`) to re-order the top 30 hits. The reranker is off by default. Turn it on with `GRAPHLEX_RERANK=true`; it downloads about 0.6 GB on first use. Set `GRAPHLEX_HYBRID_SEARCH=false` to search with embeddings only.

| Search on 55 documents | Answer accuracy | Retrieval hit | Correct refusals | Median time per answer |
|---|---|---|---|---|
| Embeddings only | 62% | 73% | 75% | 16 s |
| Hybrid | 62% | 81% | 50% | 23 s |
| Hybrid and reranker | 62% | 77% | 75% | 42 s |

Measured with the 7B model on an M3, without a file filter, over 30 questions. One question is about 4 points, so small differences may be chance. Hybrid search finds the right text more often, but answer accuracy did not change. The reranker did not help here and made answers much slower. With the file filter on, hybrid and reranker together scored 92%.

Embedding models compared on the same setup (hybrid search, reranker off, 7B answer model):

| Model and chunk size | 55 documents: accuracy | 55 documents: retrieval hit | One file: accuracy |
|---|---|---|---|
| `all-minilm`, 300 | 62% | 81% | 88% |
| `bge-m3`, 300 | 69% | 88% | 92% |
| `bge-m3`, 1100 | 64% | 88% | 92% |

`bge-m3` finds the right text more often. The accuracy differences are only one or two questions. `bge-small-en-v1.5`, the earlier default, was not part of this comparison.

A collection built before this change cannot be reused. Index your PDFs into the new default collection with `python -m scripts.reindex data/`.

## Which document

Each answer lists the file and page of the text it used. When no file is selected and more than one is indexed, the model first checks whether the question says which document it means. If it does not ("What is the total amount due?"), the reply lists the likely files and asks you to pick one. In a test on the 30 English evaluation questions, the check flagged 25 of the questions without a document name and 2 of those with one. Set `GRAPHLEX_ASK_WHICH_DOCUMENT=false` to turn it off.

A clear question is then answered from one document only, the one with the best search hit. On 43 questions over 55 documents:

| No file selected | Answer accuracy | Retrieval hit | Unanswerable refused |
|---|---|---|---|
| All documents mixed | 61% | 81% | 4 of 7 |
| One document per answer | 67% | 72% | 6 of 7 |
| One document per answer, file names in the text | 78% | 78% | 7 of 7 |

The last row comes from starting every indexed chunk with its file name and first line, so search can tell similar files apart. With a file selected, the same index scored 97% accuracy and 97% retrieval hit. The test questions name their document, sometimes in words close to the file name, so your own questions may gain less. If you indexed documents before this change, run `make reindex`.

When the best hit is in the wrong document, the right text is missed, and a question that needs several documents cannot be answered this way. Set `GRAPHLEX_ONE_DOCUMENT_PER_ANSWER=false` to mix documents again.

## Evaluation

`evals/questions.jsonl` holds 49 questions about two sample documents and five synthetic German ones. The PDFs are not in the repository. Each question lists keywords that must appear in the retrieved chunks (`evidence`) and in the answer (`answer`). Some questions have no answer in the document, and the agent should refuse those.

```bash
make eval                                            # indexes data/, then asks every question in-process
poetry run python -m evals.run_eval --api http://localhost:8000
poetry run python -m evals.run_eval --only ds- --min-accuracy 0.8
```

The report shows answer accuracy, retrieval hit rate, false refusals, correct refusals and latency (p50 and p95). A JSON copy goes to `evals/reports/`. Scoring is plain keyword matching, so a correct answer in different words can be marked wrong. Run it before a change and again after, then compare.

Latest run (30 questions, including 5 local invoice questions): answer accuracy 92%, retrieval hit rate 96%, false refusal rate 4%, correct refusal rate 100%, latency 17s p50 and 36s p95. The first run scored 81% with 15% false refusals, before the grader prompt was loosened. It ran on `qwen2.5:7b-instruct` and `all-minilm` through Ollama, with 400-character chunks because `all-minilm` has a short context window. The two remaining misses are a refusal on the inverted-index compression question and a retrieval miss on an invoice number.

Questions about documents with personal data go in `evals/local/*.jsonl`, which is gitignored. So is `data/`, where the PDFs live, so each person brings their own copies.

### When the text has no answer

The answer model replies `NOT_FOUND` when the retrieved text lacks the answer, and the app shows its normal refusal. Measured on 54 questions, 18 of them unanswerable, over 55 documents:

| 7B model | Answer accuracy | False refusals | Unanswerable refused |
|---|---|---|---|
| File selected | 97% | 0% | 100% (94% before) |
| No file selected | 75% | 22% | 100% (100% before) |

A hosted model tried through the same settings (`qwen/qwen4-35b-a3b` on NVIDIA's API) ignored the instruction and refused only half of 10 unanswerable questions on the synthetic documents. It wrote a long explanation instead, so check this again when you change models. With `GRAPHLEX_CHECK_ANSWER=true` (below) it refused 8 of the 10, with accuracy still 100% and no false refusals.

`GRAPHLEX_CHECK_ANSWER=true` adds a second call that reads the answer and refuses if it only says the information is missing. It is off by default, because on the 7B model it made results worse with a file selected:

| 7B model with the check | Answer accuracy | False refusals | Unanswerable refused |
|---|---|---|---|
| File selected | 89% | 8% | 100% |
| No file selected | 78% | 19% | 100% |

With a file selected it refused three correct answers of only a few words, such as "Random forest". Without one, it changed nothing: the one question that differs from the run above is ordinary variation between runs. Turn it on only for a model that ignores `NOT_FOUND`, and run the eval first.

### Searching across many documents

`--no-filter` searches every indexed document instead of one file, and adds the document's name to each question. Results with the 7B model, `all-minilm` embeddings and 300-character chunks:

| Indexed | Chunks | Answer accuracy | Retrieval hit | False refusals | Correct refusals |
|---|---|---|---|---|---|
| 3 documents | 25 | 88% | 96% | 4% | 100% |
| 55 documents | 5009 | 62% | 73% | 31% | 75% |

Retrieval gets much worse as the corpus grows. Without the document name in the questions, the 55-document run scored 46%.

## LoRA fine-tuning

Qwen2.5-1.5B-Instruct gets two adapters. The first grades retrieved text and the second answers German questions in Sie-form. The training data comes from synthetic documents written by a larger teacher model, so no real documents are used. Questions that look too much like the evaluation set are dropped.

```bash
poetry run pip install fpdf2
poetry run python -m lora.gen_data --n 40   # teacher = the model in GRAPHLEX_LLM_MODEL
python -m venv lora/.venv && lora/.venv/bin/pip install mlx-lm
lora/train.sh                               # Apple Silicon only
```

To grade with a separate model, set `GRAPHLEX_GRADER_MODEL` to its name on your LLM server. `train.sh` stops at the adapter files. For Ollama, merge each adapter into the base model with `mlx_lm.fuse`, then import the result with `ollama create`.

Results on the 30 evaluation questions (25 public and 5 local), run on an M3 through Ollama:

| Answer model | Grader | Answer accuracy | False refusals |
|---|---|---|---|
| 1.5B | 1.5B | 15% | 81% |
| 1.5B | 1.5B + grader adapter | 46% | 38% |
| 1.5B + tone adapter | 1.5B + grader adapter | 50% | 38% |
| 7B | 1.5B + grader adapter | 69% | 27% |
| 7B | 7B | 92% | 4% |

Correct refusals stayed at 100% in the four new runs and the 7B baseline. The grader adapter is worth using only when a 1.5B model does the answering. With a 7B model, leave `GRAPHLEX_GRADER_MODEL` empty.

The tone adapter should not be used yet. On 15 German questions it used Sie in 6 answers (the untrained model in 2), but the German was often wrong and one answer contained Chinese characters.

## Azure Kubernetes Deployment (planned)

The manifests and runbook are not written yet. The `acr-push`, `k8s-apply` and `azure-up` Makefile targets are drafts for that work. Azure for Students subscriptions have no GPU quota, so the first target is a CPU vLLM tier (`Qwen2.5-1.5B-Instruct` on `Standard_D4s_v3`). It shows PagedAttention, continuous batching and queue-depth autoscaling through the same `vllm:*` Prometheus metrics. A GPU overlay would follow once quota is approved.

## Notes

- `/ask` returns `answer`, `sources` and `refused`. When the grader finds no relevant context after two query rewrites, `refused` is true and no answer is generated.
- Generated PDFs and Qdrant storage are intentionally ignored in Git; `poetry.lock` is tracked for reproducible builds.
- The repository uses `dev` for active implementation work.
