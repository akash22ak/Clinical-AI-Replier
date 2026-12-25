"""Retrieval + generation in one call."""
from app.rag.generator import DraftResult, generate_response
from app.rag.retriever import retrieve_clinic_context


def run_rag_pipeline(text: str, intent: str) -> tuple[list[str], DraftResult]:
    chunks = retrieve_clinic_context(text)
    return chunks, generate_response(text, intent, chunks)
