from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GRAPHLEX_", env_file=".env", env_ignore_empty=True, extra="ignore")

    # Chat LLM (vLLM OpenAI-compatible server)
    llm_base_url: str = "http://localhost:8001/v1"
    llm_api_key: str = "not-needed"
    llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    llm_temperature: float = 0.0
    llm_timeout: float = 60.0
    llm_max_retries: int = 2
    # A second call that reads the answer and refuses if it only says the information is missing.
    # For models that ignore the NOT_FOUND instruction.
    check_answer: bool = False
    grader_model: str | None = None  # e.g. a LoRA adapter; falls back to llm_model

    # Embedding server (second vLLM instance in --task embed mode)
    embedding_base_url: str = "http://localhost:8002/v1"
    embedding_api_key: str = "not-needed"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection_name: str = "graphlex_docs_hybrid_1024"

    # Retrieval / chunking
    chunk_size: int = 1100
    chunk_overlap: int = 150
    retrieval_k: int = 10
    summary_k: int = 8
    # With no file selected, ask which document is meant instead of answering from any of them.
    ask_which_document: bool = True
    # With no file selected, answer from the single document the question refers to.
    one_document_per_answer: bool = True
    # Keyword (BM25) search next to the embeddings, and a cross-encoder that re-orders the hits.
    hybrid_search: bool = True
    rerank: bool = False  # doubled answer time without better answers in our eval
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rerank_candidates: int = 30

    # Streamlit -> FastAPI hop
    api_base_url: str = "http://localhost:8000"

    # Langfuse (Cloud free tier)
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Blob storage (used from Phase 5 onward)
    blob_connection_string: str | None = None
    blob_container: str = "graphlex-docs"

    log_level: str = "INFO"


settings = Settings()
