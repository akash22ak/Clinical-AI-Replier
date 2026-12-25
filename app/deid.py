"""
De-identification (FR-03) with Microsoft Presidio: PII is masked before any
LLM call. Still applied with a local model, so the same pipeline stays safe if
the model is ever swapped for a hosted one, and checkpoints hold no raw text.

Needs: python -m spacy download en_core_web_lg

Known gap: MRN, account and device numbers have no built-in recognizer. They
need a custom PatternRecognizer once the clinic's ID formats are known.
"""
from functools import lru_cache
from threading import Lock

from pydantic import BaseModel

# DATE_TIME is deliberately absent: scheduling needs dates.
ENTITIES = [
    "PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "LOCATION", "MEDICAL_LICENSE",
    "US_SSN", "US_DRIVER_LICENSE", "IP_ADDRESS", "URL",
]
# Some recognizers match any short number at near-zero confidence; without a
# floor, "10 am" or "2 tablets" would be masked as a driver's licence.
MIN_SCORE = 0.35

_load_lock = Lock()


class DeidResult(BaseModel):
    anonymized: str
    original: str


@lru_cache
def _build_engines() -> tuple:
    # Imported here: Presidio pulls in spaCy, which is slow to load.
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine

    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
    })
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    return analyzer, AnonymizerEngine()


def _engines() -> tuple:
    with _load_lock:  # two first messages at once must not load spaCy twice
        return _build_engines()


def deidentify(text: str) -> DeidResult:
    analyzer, anonymizer = _engines()
    found = analyzer.analyze(
        text=text, entities=ENTITIES, language="en", score_threshold=MIN_SCORE
    )
    return DeidResult(
        anonymized=anonymizer.anonymize(text=text, analyzer_results=found).text, original=text
    )
