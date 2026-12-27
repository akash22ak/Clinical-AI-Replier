"""Retrieval + generation in one call."""
from app.clinic import clinic_directory
from app.rag.generator import DraftResult, generate_response
from app.rag.retriever import retrieve_clinic_context


def run_rag_pipeline(text: str, intent: str) -> tuple[list[str], DraftResult]:
    # Doctors and hours change, so they come from the database, not the index.
    chunks = [*retrieve_clinic_context(text), clinic_directory()]
    return chunks, generate_response(text, intent, chunks)
