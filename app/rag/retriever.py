"""
Hybrid retrieval over static clinic information (never patient records):
Chroma embeddings for meaning + BM25 for exact words, merged with RRF.

Rebuild after editing documents/ or changing the embedding model, then restart
the backend:
    python -m app.rag.retriever
"""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

import chromadb
from langchain.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

DOCUMENTS_DIR = Path(__file__).parent / "documents"
COLLECTION_NAME = "clinic_info"
TOP_K = 4


class QwenEmbeddings(OllamaEmbeddings):
    """Qwen3-Embedding expects an instruction on queries, but not on documents."""

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(
            "Instruct: Given a patient's question, retrieve clinic information that answers it\n"
            f"Query:{text}"
        )


def _embeddings() -> QwenEmbeddings:
    s = get_settings()
    return QwenEmbeddings(
        model=s.ollama_embedding_model,
        base_url=s.ollama_base_url,
        client_kwargs={"timeout": s.ollama_timeout_seconds},
    )


def _client():
    return chromadb.PersistentClient(path=get_settings().chroma_persist_dir)


def load_chunks() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n# ", "\n\n", "\n", " "]
    )
    return [
        Document(page_content=chunk, metadata={"source": path.name})
        for path in sorted(DOCUMENTS_DIR.glob("*.md"))
        for chunk in splitter.split_text(path.read_text(encoding="utf-8"))
    ]


def _fingerprint(chunks: list[Document]) -> str:
    return hashlib.sha256("\0".join(c.page_content for c in chunks).encode()).hexdigest()


def build_index() -> int:
    """Replace the whole index. Safe to rerun: chunks never accumulate."""
    chunks = load_chunks()
    # Embed first: if Ollama is down, the existing index stays intact.
    vectors = _embeddings().embed_documents([c.page_content for c in chunks])
    client = _client()
    if COLLECTION_NAME in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine",
                  "embedding_model": get_settings().ollama_embedding_model,
                  "documents": _fingerprint(chunks)},
    )
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=[c.page_content for c in chunks],
        metadatas=[c.metadata for c in chunks],
        embeddings=vectors,
    )
    return len(chunks)


def index_problem() -> str | None:
    """Why the index can't be used, or None. An empty index would otherwise
    just return nothing, and vectors from another model return nonsense."""
    fix = "Run: python -m app.rag.retriever"
    try:
        collection = _client().get_collection(COLLECTION_NAME)
    except Exception:
        return f"The clinic information index has not been built. {fix}"
    if collection.count() == 0:
        return f"The clinic information index is empty. {fix}"
    if (collection.metadata or {}).get("embedding_model") != get_settings().ollama_embedding_model:
        return f"The index was built with a different embedding model. {fix}"
    if collection.metadata.get("documents") != _fingerprint(load_chunks()):
        return f"The clinic documents changed after the index was built. {fix}"
    return None


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@lru_cache
def _get_retriever() -> EnsembleRetriever:
    problem = index_problem()
    if problem:
        raise RuntimeError(problem)
    dense = Chroma(
        client=_client(), collection_name=COLLECTION_NAME, embedding_function=_embeddings()
    ).as_retriever(search_kwargs={"k": TOP_K})
    sparse = BM25Retriever.from_documents(load_chunks(), preprocess_func=_words, k=TOP_K)
    return EnsembleRetriever(retrievers=[sparse, dense], weights=[0.5, 0.5])


def retrieve_clinic_context(query: str) -> list[str]:
    return [d.page_content for d in _get_retriever().invoke(query)[:TOP_K]]


if __name__ == "__main__":
    print(f"Indexed {build_index()} chunks with {get_settings().ollama_embedding_model}.")
