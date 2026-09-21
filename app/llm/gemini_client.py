"""
Single place that constructs the Gemini chat model. Everything else in
app/llm/ imports get_chat_model() rather than instantiating its own client,
so swapping providers later (per the TDD's "Gemini / OpenAI" tech stack
line) only touches this file.
"""
from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings


@lru_cache
def get_chat_model(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=temperature,
    )
