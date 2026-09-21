import pytest
from pydantic import ValidationError

from app.models.schemas import Intent, Message, MessageStatus, RiskLevel


def test_message_defaults_to_pending():
    m = Message(message_id="M1", patient_id="P001", text="hello")
    assert m.status == MessageStatus.PENDING
    assert m.edited is False
    assert m.source_citations == []


def test_message_rejects_invalid_intent():
    with pytest.raises(ValidationError):
        Message(message_id="M1", patient_id="P001", text="hi", intent="NOT_A_REAL_INTENT")


def test_message_accepts_valid_intent_and_risk():
    m = Message(
        message_id="M1",
        patient_id="P001",
        text="What are your timings?",
        intent=Intent.CLINIC_INFORMATION,
        risk=RiskLevel.LOW,
    )
    assert m.intent == Intent.CLINIC_INFORMATION
    assert m.risk == RiskLevel.LOW
