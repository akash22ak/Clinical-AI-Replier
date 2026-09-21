"""
RAG layer over ChromaDB. Clinic-level/static info only (FR-07) -- patient
records never go in here (see Assumptions: RAG is not the source of patient
data, MongoDB is).

Run `python -m app.rag.chroma_store` once to (re)build the persisted index
from the markdown files in app/rag/documents/.
"""
import glob
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import get_settings

DOCUMENTS_DIR = os.path.join(os.path.dirname(__file__), "documents")
COLLECTION_NAME = "clinic_info"


def _get_embeddings():
    settings = get_settings()
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", google_api_key=settings.gemini_api_key
    )


def build_index() -> None:
    """Chunk every doc in documents/ and (re)write the persisted Chroma store."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    texts, metadatas = [], []
    for path in sorted(glob.glob(os.path.join(DOCUMENTS_DIR, "*.md"))):
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        for chunk in splitter.split_text(raw):
            texts.append(chunk)
            metadatas.append({"source": os.path.basename(path)})

    Chroma.from_texts(
        texts=texts,
        embedding=_get_embeddings(),
        metadatas=metadatas,
        collection_name=COLLECTION_NAME,
        persist_directory=settings.chroma_persist_dir,
    )
    print(f"Indexed {len(texts)} chunks from {DOCUMENTS_DIR}.")


def get_store() -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def retrieve_clinic_context(query: str, k: int = 4) -> list[str]:
    """Return the top-k relevant chunks of clinic info as plain strings."""
    store = get_store()
    docs = store.similarity_search(query, k=k)
    return [d.page_content for d in docs]


if __name__ == "__main__":
    build_index()
