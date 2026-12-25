import pytest
from pydantic import ValidationError

from app.data import (
    AppointmentAction, AppointmentProposal, DoctorRespondIn, Intent, Message, MessageIn,
    MessagePatientView, MessageStatus, RiskLevel,
)


def test_message_defaults():
    m = Message(message_id="M1", patient_id="P001", text="hello")
    assert m.status == MessageStatus.PENDING
    assert [e.status for e in m.status_history] == [MessageStatus.PENDING]
    assert m.edited is False
    assert m.created_at.tzinfo is not None


def test_message_rejects_invalid_intent():
    with pytest.raises(ValidationError):
        Message(message_id="M1", patient_id="P001", text="hi", intent="NOT_REAL")


def test_message_accepts_valid_intent_and_risk():
    m = Message(message_id="M1", patient_id="P001", text="hi",
                intent="CLINIC_INFORMATION", risk="LOW")
    assert (m.intent, m.risk) == (Intent.CLINIC_INFORMATION, RiskLevel.LOW)


@pytest.mark.parametrize("text", ["", "   ", "x" * 2001])
def test_blank_or_huge_text_is_rejected(text):
    with pytest.raises(ValidationError):
        MessageIn(patient_id="P001", text=text)
    with pytest.raises(ValidationError):
        DoctorRespondIn(doctor_id="D001", final_response=text)


def test_patient_view_has_no_internal_fields():
    internal = {"draft_response", "clinical_reasoning", "risk", "risk_confidence", "intent",
                "validation", "hitl_reason", "source_citations", "resolved_by"}
    assert not internal & set(MessagePatientView.model_fields)


def test_patient_does_not_see_an_offer_before_the_doctor_approves():
    m = Message(message_id="M1", patient_id="P001", text="hi", status=MessageStatus.HITL_PENDING,
                proposal=AppointmentProposal(action=AppointmentAction.CANCEL))
    assert MessagePatientView.from_message(m).proposal is None
    m.status = MessageStatus.HITL_RESOLVED
    assert MessagePatientView.from_message(m).proposal is not None
