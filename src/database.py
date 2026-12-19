import logging
import os
from functools import lru_cache

from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from src.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    # check_embedding_ctx_length=False: OpenAIEmbeddings otherwise assumes a
    # tiktoken-tokenizable OpenAI model, which breaks against non-OpenAI servers.
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        check_embedding_ctx_length=False,
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.collection_name,
        embedding=get_embeddings(),
    )


def ensure_collection() -> None:
    """Create the collection if absent; verify its dimension otherwise. Never drops data."""
    client = get_qdrant_client()
    if client.collection_exists(settings.collection_name):
        info = client.get_collection(settings.collection_name)
        existing_size = info.config.params.vectors.size
        if existing_size != settings.embedding_dim:
            raise RuntimeError(
                f"Collection '{settings.collection_name}' has vector size {existing_size}, "
                f"but settings.embedding_dim is {settings.embedding_dim}. Refusing to write."
            )
        return

    client.create_collection(
        collection_name=settings.collection_name,
        vectors_config=models.VectorParams(size=settings.embedding_dim, distance=models.Distance.COSINE),
    )
    logger.info("Created Qdrant collection %s (dim=%d)", settings.collection_name, settings.embedding_dim)


def _delete_existing_chunks(file_name: str) -> None:
    """Remove any previously indexed chunks for this file so re-ingesting replaces, not duplicates."""
    client = get_qdrant_client()
    if not client.collection_exists(settings.collection_name):
        return
    client.delete(
        collection_name=settings.collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="metadata.source_file", match=models.MatchValue(value=file_name))]
            )
        ),
    )


def index_document(file_path: str, display_name: str | None = None, on_progress=None) -> int:
    """Index a PDF into Qdrant and return the number of chunks. Raises on failure."""
    ensure_collection()

    raw_docs = PyPDFLoader(file_path).load()
    file_name = display_name or os.path.basename(file_path)
    total_pages = len(raw_docs) or 1

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "•", " ", ""],
    )

    all_chunks = []
    for i, page in enumerate(raw_docs):
        page_chunks = splitter.split_documents([page])
        for chunk in page_chunks:
            chunk.metadata["source_file"] = file_name
            chunk.metadata["page_label"] = i + 1
        all_chunks.extend(page_chunks)
        if on_progress:
            on_progress(int((i + 1) / total_pages * 100))

    # Delete only after parsing succeeded, so a bad PDF does not wipe the old index.
    _delete_existing_chunks(file_name)
    if all_chunks:
        get_vector_store().add_documents(all_chunks)
    return len(all_chunks)


def process_document(file_path: str, display_name: str | None = None):
    """Generator wrapper kept for callers that want (percent, result) tuples."""
    try:
        chunk_count = index_document(file_path, display_name, on_progress=None)
        yield 100, chunk_count
    except Exception as e:
        logger.exception("Failed to process document %s", file_path)
        yield 0, str(e)


def search_knowledge(query: str, filter_file: str | None = None, k: int | None = None):
    """
    Perform vector similarity search with optional file-based filtering.
    """
    qdrant_filter = None
    if filter_file:
        qdrant_filter = models.Filter(
            must=[models.FieldCondition(key="metadata.source_file", match=models.MatchValue(value=filter_file))]
        )

    return get_vector_store().similarity_search(query, k=k or settings.retrieval_k, filter=qdrant_filter)
