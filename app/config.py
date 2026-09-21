"""
Centralized app configuration.
Everything reads from environment variables via .env -- no hardcoded secrets.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # MongoDB (local mongod)
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "clinic_ai_replier"

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-pro"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_store"

    # App
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    backend_base_url: str = "http://localhost:8000"

    # Routing policy (FR-06 + risk policy)
    # Route to HITL if risk != LOW, OR confidence < this threshold,
    # OR the response-validation step finds the draft isn't grounded in context.
    risk_hitl_min_confidence: float = 0.7

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Cached singleton so we don't re-parse .env on every import."""
    return Settings()
