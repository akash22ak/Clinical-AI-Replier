"""
FR-04 (Intent Classification) + FR-05 (Risk Classification).

Both are done in a single structured call so the model reasons about intent
and risk together (a SYMPTOM_ESCALATION message and its risk are related
judgments) while still returning clean, separately-typed fields.
"""
from pydantic import BaseModel, Field

from app.llm.gemini_client import get_chat_model
from app.models.schemas import Intent, RiskLevel

SYSTEM_PROMPT = """You are a triage classifier for a clinic patient-messaging \
system. Classify the patient's message into exactly one intent and one risk \
level.

Intent options: SCHEDULING, CANCELLATION, CLINIC_INFORMATION, \
PRESCRIPTION_REFILL, MEDICATION_QUESTION, SYMPTOM_ESCALATION, \
MEDICAL_ADVICE, GENERAL_QUERY, UNKNOWN.

Risk options: LOW, MEDIUM, HIGH.
- LOW: routine, no clinical judgment needed (e.g. clinic hours, scheduling).
- MEDIUM: needs a doctor's review before acting (e.g. prescription refills,
  medication questions).
- HIGH: any mention of acute/worsening symptoms, safety concerns, or\
  anything that could indicate a medical emergency.

Provide a confidence score (0-1) for each classification. When uncertain,\
lower the confidence rather than guessing.

The message text you receive has already had PII masked (e.g. <PERSON>,\
<PHONE_NUMBER>) -- ignore the placeholders, they don't affect classification.
"""


class IntentRiskResult(BaseModel):
    intent: Intent
    intent_confidence: float = Field(ge=0, le=1)
    risk: RiskLevel
    risk_confidence: float = Field(ge=0, le=1)


def classify_intent_risk(deidentified_text: str) -> IntentRiskResult:
    model = get_chat_model().with_structured_output(IntentRiskResult)
    result = model.invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("human", f"Patient message: {deidentified_text}"),
        ]
    )
    return result
