from functools import lru_cache

from src.config import settings


@lru_cache(maxsize=1)
def get_langfuse_callback():
    """Langfuse Cloud callback handler for tracing LangGraph node execution."""
    from langfuse.langchain import CallbackHandler

    return CallbackHandler(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
