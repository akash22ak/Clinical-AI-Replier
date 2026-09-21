"""
De-identification (FR-03) using Microsoft Presidio.

Masks PII in patient text/context *before* it's sent to the external LLM.
Uses a real AnalyzerEngine + AnonymizerEngine (not a stub) per project spec.

Requires a spaCy model, e.g.:
    python -m spacy download en_core_web_lg
"""
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

# Entities relevant to a clinic messaging context. Presidio's defaults cover
# far more (crypto wallets, IBANs, etc.) that just add noise here.
ENTITIES = [
    "PERSON",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "DATE_TIME",
    "LOCATION",
    "MEDICAL_LICENSE",
    "US_SSN",
]


@lru_cache
def _get_analyzer() -> AnalyzerEngine:
    nlp_configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
    }
    provider = NlpEngineProvider(nlp_configuration=nlp_configuration)
    nlp_engine = provider.create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])


@lru_cache
def _get_anonymizer() -> AnonymizerEngine:
    return AnonymizerEngine()


def deidentify(text: str) -> str:
    """
    Replace PII in `text` with entity-type placeholders, e.g.
    "John Doe" -> "<PERSON>", "9876543210" -> "<PHONE_NUMBER>".

    This is intentionally one-way for the LLM call: the LLM only ever sees
    masked text. The backend re-attaches real patient identity separately
    from MongoDB when persisting/displaying results -- the LLM never needs
    the real PII to do its job.
    """
    results = _get_analyzer().analyze(text=text, entities=ENTITIES, language="en")
    anonymized = _get_anonymizer().anonymize(text=text, analyzer_results=results)
    return anonymized.text
