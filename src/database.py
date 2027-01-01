import logging
import os
from functools import lru_cache

from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from src.config import settings

logger = logging.getLogger(__name__)

SPARSE_NAME = "bm25"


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
    hybrid = {}
    if settings.hybrid_search:
        hybrid = {
            "retrieval_mode": RetrievalMode.HYBRID,
            "sparse_embedding": FastEmbedSparse(model_name="Qdrant/bm25"),
            "sparse_vector_name": SPARSE_NAME,
        }
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.collection_name,
        embedding=get_embeddings(),
        **hybrid,
    )


@lru_cache(maxsize=1)
def get_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=settings.reranker_model)


def _rerank(query: str, docs: list, k: int) -> list:
    """Order docs by cross-encoder score and keep the best k."""
    if not docs:
        return docs
    scores = list(get_reranker().rerank(query, [d.page_content for d in docs]))
    ranked = sorted(zip(scores, docs, strict=True), key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in ranked[:k]]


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
        if settings.hybrid_search and SPARSE_NAME not in (info.config.params.sparse_vectors or {}):
            raise RuntimeError(
                f"Collection '{settings.collection_name}' has no keyword index. Index into a new collection "
                "(GRAPHLEX_COLLECTION_NAME) or set GRAPHLEX_HYBRID_SEARCH=false."
            )
        return

    sparse = {SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)}
    client.create_collection(
        collection_name=settings.collection_name,
        vectors_config=models.VectorParams(size=settings.embedding_dim, distance=models.Distance.COSINE),
        sparse_vectors_config=sparse if settings.hybrid_search else None,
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


def list_documents() -> list[str]:
    """Return the distinct source filenames in the collection."""
    client = get_qdrant_client()
    if not client.collection_exists(settings.collection_name):
        return []

    seen: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.collection_name,
            scroll_filter=None,
            limit=256,
            offset=offset,
            with_payload=["metadata"],
            with_vectors=False,
        )
        for point in points:
            name = (point.payload or {}).get("metadata", {}).get("source_file")
            if name:
                seen.add(name)
        if offset is None:
            return sorted(seen)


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

    # Each chunk names its document, so search can tell similar files apart.
    first_page = raw_docs[0].page_content if raw_docs else ""
    title = next((line.strip() for line in first_page.splitlines() if line.strip()), "")[:100]
    header = f"{os.path.splitext(file_name)[0]} | {title}\n"

    all_chunks = []
    for i, page in enumerate(raw_docs):
        page_chunks = splitter.split_documents([page])
        for chunk in page_chunks:
            chunk.page_content = header + chunk.page_content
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


def search_knowledge(query: str, filter_file: str | None = None, k: int | None = None):
    """
    Search by meaning and keywords, optionally limited to one file, then rerank.
    """
    qdrant_filter = None
    if filter_file:
        qdrant_filter = models.Filter(
            must=[models.FieldCondition(key="metadata.source_file", match=models.MatchValue(value=filter_file))]
        )

    k = k or settings.retrieval_k
    fetch = max(k, settings.rerank_candidates) if settings.rerank else k
    docs = get_vector_store().similarity_search(query, k=fetch, filter=qdrant_filter)
    return _rerank(query, docs, k) if settings.rerank else docs
