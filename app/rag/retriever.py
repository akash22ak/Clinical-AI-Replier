"""
Hybrid retrieval over static clinic information (never patient records):
Chroma embeddings for meaning + BM25 for exact words, merged with RRF.

A clinic can have its own documents in documents/<clinic_id>/. The others share
the files directly in documents/.

Rebuild after editing documents/ or changing the embedding model, then restart
the backend:
    python -m app.rag.retriever
"""
import hashlib
import re
from functools import lru_cache
from pathlib import Path
from threading import RLock

import chromadb
from langchain.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.functions import MAIN_CLINIC, current_clinic, list_clinics, use_clinic

DOCUMENTS_DIR = Path(__file__).parent / "documents"
CANDIDATES = 8  # more than the reply needs: reranking picks from these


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


_opening = RLock()


def _client():
    with _opening:  # opened by two threads at once, Chroma tells one of them that nothing is there
        return chromadb.PersistentClient(path=get_settings().chroma_persist_dir)


def _source() -> tuple[str, Path]:
    """The current clinic's Chroma collection and folder."""
    own = DOCUMENTS_DIR / current_clinic()
    if current_clinic() != MAIN_CLINIC and own.is_dir():
        return f"clinic_info_{current_clinic()}", own
    return "clinic_info", DOCUMENTS_DIR


def load_chunks() -> list[Document]:
    """
    One passage per topic, so a search hit is a complete answer: each "# "
    section, and each question in a Q/A section. The title stays in the text
    (it helps the search) and is what replies cite as their source.
    """
    chunks = []
    for path in sorted(_source()[1].glob("*.md")):
        for section in re.split(r"^# ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]:
            heading, _, body = section.partition("\n")
            for title, text in _passages(heading.strip(), body.strip()):
                chunks.append(Document(
                    page_content=f"{title}\n{text}", metadata={"source": path.name, "title": title}))
    return chunks


def _passages(heading: str, body: str) -> list[tuple[str, str]]:
    questions = re.findall(r"^Q:\s*(.+?)\nA:\s*(.+?)(?=\n\s*\nQ:|\Z)", body, re.MULTILINE | re.DOTALL)
    if questions:
        return [(" ".join(q.split()), a.strip()) for q, a in questions]
    parts = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100).split_text(body)
    return [(heading, part) for part in parts]


def _fingerprint(chunks: list[Document]) -> str:
    return hashlib.sha256("\0".join(c.page_content for c in chunks).encode()).hexdigest()


def build_index() -> int:
    """Replace the current clinic's index. Safe to rerun: chunks never accumulate."""
    chunks, name = load_chunks(), _source()[0]
    # Embed first: if Ollama is down, the existing index stays intact.
    vectors = _embeddings().embed_documents([c.page_content for c in chunks])
    client = _client()
    if name in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(
        name,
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
        collection = _client().get_collection(_source()[0])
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
def _retriever(name: str) -> EnsembleRetriever:
    """`name` is the current clinic's collection: one cached search per collection."""
    problem = index_problem()
    if problem:
        raise RuntimeError(problem)
    dense = Chroma(
        client=_client(), collection_name=name, embedding_function=_embeddings()
    ).as_retriever(search_kwargs={"k": CANDIDATES})
    sparse = BM25Retriever.from_documents(load_chunks(), preprocess_func=_words, k=CANDIDATES)
    return EnsembleRetriever(retrievers=[sparse, dense], weights=[0.5, 0.5])


def search(queries: list[str]) -> list[Document]:
    """
    Candidates for all wordings of one question, best first. Results are merged
    by rank (RRF), because scores of different searches can't be compared.
    """
    scores: dict[str, float] = {}
    found: dict[str, Document] = {}
    for query in dict.fromkeys(q.strip() for q in queries if q.strip()):
        with _opening:
            retriever = _retriever(_source()[0])
        for rank, doc in enumerate(retriever.invoke(query)):
            found[doc.page_content] = doc
            scores[doc.page_content] = scores.get(doc.page_content, 0) + 1 / (60 + rank)
    return [found[key] for key in sorted(scores, key=scores.get, reverse=True)][:CANDIDATES]


if __name__ == "__main__":
    done = set()
    for clinic in list_clinics():
        with use_clinic(clinic.clinic_id):
            if _source()[0] not in done:
                done.add(_source()[0])
                print(f"Indexed {build_index()} chunks with {get_settings().ollama_embedding_model} ({_source()[0]}).")
