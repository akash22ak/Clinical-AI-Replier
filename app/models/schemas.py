"""
Core data schemas for MongoDB collections: patients, appointments, messages.
These are the single source of truth for shape -- API, DB layer, and LangGraph
state should all import from here rather than re-defining dicts ad hoc.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Optional

from pydantic import BaseModel, EmailStr, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Intent(StrEnum):
    SCHEDULING = "SCHEDULING"
    CANCELLATION = "CANCELLATION"
    CLINIC_INFORMATION = "CLINIC_INFORMATION"
    PRESCRIPTION_REFILL = "PRESCRIPTION_REFILL"
    MEDICATION_QUESTION = "MEDICATION_QUESTION"
    SYMPTOM_ESCALATION = "SYMPTOM_ESCALATION"
    MEDICAL_ADVICE = "MEDICAL_ADVICE"
    GENERAL_QUERY = "GENERAL_QUERY"
    UNKNOWN = "UNKNOWN"


class RiskLevel(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class MessageStatus(StrEnum):
    PENDING = "PENDING"                # just received, background processing not finished
    AUTO_SENT = "AUTO_SENT"            # low risk, grounded, sent without a human
    HITL_PENDING = "HITL_PENDING"      # waiting in the doctor's queue
    HITL_RESOLVED = "HITL_RESOLVED"    # doctor approved/edited and it was sent


class AppointmentStatus(StrEnum):
    BOOKED = "BOOKED"
    CANCELLED = "CANCELLED"


# ---------------------------------------------------------------------------
# Patient
# ---------------------------------------------------------------------------

class Patient(BaseModel):
    patient_id: str
    name: str
    dob: str  # ISO date, e.g. "1995-04-10"
    email: Optional[EmailStr] = None
    phone: Optional[str] = None


# ---------------------------------------------------------------------------
# Appointment
# ---------------------------------------------------------------------------

class Appointment(BaseModel):
    appointment_id: str
    patient_id: str
    doctor_id: str
    start: datetime
    end: datetime
    status: AppointmentStatus = AppointmentStatus.BOOKED


# ---------------------------------------------------------------------------
# Message (the core object the whole workflow revolves around)
# ---------------------------------------------------------------------------

class ValidationResult(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)


class MessageIn(BaseModel):
    """What the patient POSTs."""
    patient_id: str
    text: str


class Message(BaseModel):
    message_id: str
    patient_id: str
    text: str

    intent: Optional[Intent] = None
    intent_confidence: Optional[float] = None

    risk: Optional[RiskLevel] = None
    risk_confidence: Optional[float] = None

    draft_response: Optional[str] = None
    clinical_reasoning: Optional[str] = None
    source_citations: list[str] = Field(default_factory=list)

    validation: Optional[ValidationResult] = None

    status: MessageStatus = MessageStatus.PENDING

    final_response: Optional[str] = None
    resolved_by: Optional[str] = None   # "AUTO" or a doctor_id
    edited: bool = False                # did the doctor change the draft?

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DoctorRespondIn(BaseModel):
    """What the doctor POSTs to resolve a HITL item."""
    doctor_id: str
    final_response: str
