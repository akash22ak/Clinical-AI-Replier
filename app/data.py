"""
All schemas and enums: the single source of truth for data shapes. API, DB
layer and graph import from here rather than passing ad-hoc dicts around.
"""
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Optional

from pydantic import BaseModel, EmailStr, Field, StringConstraints


def utcnow() -> datetime:
    """Always timezone-aware: naive and aware datetimes silently never match."""
    return datetime.now(timezone.utc)


# --- Enums -------------------------------------------------------------------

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
    PENDING = "PENDING"                # received, pipeline not finished
    AUTO_SENT = "AUTO_SENT"            # answered without a human
    HITL_PENDING = "HITL_PENDING"      # waiting in the doctor's queue
    HITL_RESOLVED = "HITL_RESOLVED"    # doctor approved/edited, patient sees it


class AppointmentStatus(StrEnum):
    BOOKED = "BOOKED"
    CANCELLED = "CANCELLED"


class AppointmentAction(StrEnum):
    BOOK = "BOOK"
    RESCHEDULE = "RESCHEDULE"
    CANCEL = "CANCEL"
    VIEW = "VIEW"      # "when is my appointment?"
    OTHER = "OTHER"    # a general question about appointments -> answer from RAG


class ProposalStatus(StrEnum):
    PENDING = "PENDING"      # waiting for the patient to confirm
    CONFIRMED = "CONFIRMED"
    DECLINED = "DECLINED"
    FAILED = "FAILED"        # e.g. someone else took the slot first


# --- Stored documents --------------------------------------------------------

class Patient(BaseModel):
    patient_id: str
    name: str
    dob: str  # ISO date, e.g. "1995-04-10"
    email: Optional[EmailStr] = None
    phone: Optional[str] = None


class Appointment(BaseModel):
    appointment_id: str
    patient_id: str
    doctor_id: str
    start: datetime
    end: datetime
    status: AppointmentStatus = AppointmentStatus.BOOKED


class AppointmentProposal(BaseModel):
    """A change the backend offers. Nothing happens until the patient confirms."""
    action: AppointmentAction
    appointment_id: Optional[str] = None      # existing one (RESCHEDULE / CANCEL)
    current_start: Optional[datetime] = None  # existing time, guards stale offers
    start: Optional[datetime] = None          # offered slot (BOOK / RESCHEDULE)
    end: Optional[datetime] = None
    status: ProposalStatus = ProposalStatus.PENDING
    outcome: Optional[str] = None             # shown to the patient afterwards


class StatusEvent(BaseModel):
    status: MessageStatus
    at: datetime = Field(default_factory=utcnow)


class ValidationResult(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)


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
    hitl_reason: Optional[str] = None

    proposal: Optional[AppointmentProposal] = None
    # Fixed safety text (never LLM-written) shown while a doctor is still reviewing.
    patient_notice: Optional[str] = None

    status: MessageStatus = MessageStatus.PENDING
    status_history: list[StatusEvent] = Field(
        default_factory=lambda: [StatusEvent(status=MessageStatus.PENDING)]
    )
    final_response: Optional[str] = None
    resolved_by: Optional[str] = None  # "AUTO" or a doctor_id
    edited: bool = False

    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


# --- API input / output ------------------------------------------------------

NonBlankText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class MessageIn(BaseModel):
    patient_id: str
    text: NonBlankText


class DoctorRespondIn(BaseModel):
    doctor_id: str
    final_response: NonBlankText


class ProposalReplyIn(BaseModel):
    patient_id: str
    accept: bool


class ProposalPatientView(BaseModel):
    action: AppointmentAction
    start: Optional[datetime] = None
    status: ProposalStatus
    outcome: Optional[str] = None


class MessagePatientView(BaseModel):
    """The ONLY message shape patients receive: no draft, risk or reasoning."""
    message_id: str
    patient_id: str
    text: str
    status: MessageStatus
    final_response: Optional[str] = None
    patient_notice: Optional[str] = None
    proposal: Optional[ProposalPatientView] = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_message(cls, message: Message) -> "MessagePatientView":
        view = cls.model_validate(message.model_dump())
        # An offer the doctor hasn't approved yet is still a draft.
        if message.status not in (MessageStatus.AUTO_SENT, MessageStatus.HITL_RESOLVED):
            view.proposal = None
        return view
