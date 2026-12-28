"""
Centralized app configuration. Everything is read from environment variables /
.env, so moving to another machine or model never needs a code change.
"""
from functools import lru_cache
from zoneinfo import ZoneInfo

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # MongoDB (local mongod OR Atlas -- only the URI differs)
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "clinic_ai_replier"

    # Ollama serves both the chat model and the embedding model locally
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    ollama_embedding_model: str = "qwen3-embedding:8b"
    # Ollama's default context is small and it truncates silently when exceeded.
    ollama_num_ctx: int = 8192
    # Generous: the first call also loads the model, and CPU-only is slow.
    ollama_timeout_seconds: float = 300.0

    # RAG + durable LangGraph checkpoints
    chroma_persist_dir: str = "./chroma_store"
    checkpoint_db_path: str = "./checkpoints.sqlite"

    # Clinic. Departments, doctors and their hours live in MongoDB, not here.
    clinic_timezone: str = "Asia/Kolkata"
    emergency_number: str = "112"

    # App
    backend_base_url: str = "http://localhost:8000"

    # Logins
    session_hours: int = 12
    allow_registration: bool = True  # patients can create their own account
    demo_password: str = ""  # empty: app.seed makes one up and prints it

    # Messages the AI works on at the same time. 0: run `python -m app.worker` separately.
    worker_threads: int = 2

    # Optional: a health record system that speaks FHIR R4 (see app/ehr.py)
    ehr_base_url: str = ""
    ehr_token: str = ""

    # HITL routing policy: below these, a doctor reviews the message.
    # `python -m app.evaluate` shows what other values would have done.
    intent_hitl_min_confidence: float = 0.6
    risk_hitl_min_confidence: float = 0.7

    # One more short LLM call per question. Turn off on a slow computer.
    rerank_enabled: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.clinic_timezone)


@lru_cache
def get_settings() -> Settings:
    """Cached singleton so .env is parsed once per process."""
    return Settings()
