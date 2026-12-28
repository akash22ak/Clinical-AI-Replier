"""
All schemas and enums: the single source of truth for data shapes. API, DB
layer and graph import from here rather than passing ad-hoc dicts around.
"""
from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Annotated, Optional

from pydantic import BaseModel, EmailStr, Field, StringConstraints, model_validator

from app.config import get_settings


def utcnow() -> datetime:
    """Always timezone-aware: naive and aware datetimes silently never match."""
    return datetime.now(timezone.utc)


def format_slot(start: datetime) -> str:
    local = start.astimezone(get_settings().tz)
    return f"{local:%A}, {local.day} {local:%B %Y} at {local.hour % 12 or 12}:{local:%M %p}"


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
    HITL_PENDING = "HITL_PENDING"      # waiting in a doctor's queue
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
    PENDING = "PENDING"        # waiting for the patient to choose
    PROCESSING = "PROCESSING"  # choice saved, change being made
    CONFIRMED = "CONFIRMED"
    DECLINED = "DECLINED"
    FAILED = "FAILED"          # e.g. someone else took the slot first


class Sender(StrEnum):
    PATIENT = "PATIENT"
    CLINIC = "CLINIC"


# --- Clinic structure --------------------------------------------------------

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class Department(BaseModel):
    department_id: str  # readable slug, e.g. "dermatology": small models copy it reliably
    name: ShortText
    description: str = ""
    # Everyday words that point here ("skin", "child"). Checked by code, so
    # routing doesn't rest on the model alone.
    keywords: list[str] = Field(default_factory=list)
    # Where requests go when nothing points to another department.
    is_default: bool = False


class TimeOffIn(BaseModel):
    start_date: date
    end_date: date  # inclusive
    reason: Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)] = ""

    @model_validator(mode="after")
    def _ordered(self) -> "TimeOffIn":
        if self.end_date < self.start_date:
            raise ValueError("leave must end on or after its first day")
        return self


class TimeOff(TimeOffIn):
    time_off_id: str


class Doctor(BaseModel):
    doctor_id: str
    name: str  # always starts with "Dr. "
    department_id: str
    profile: str = ""
    time_off: list[TimeOff] = Field(default_factory=list)
    active: bool = True


# --- Patients and appointments -----------------------------------------------

class Patient(BaseModel):
    patient_id: str
    name: str
    dob: str  # ISO date, e.g. "1995-04-10"
    email: Optional[EmailStr] = None
    phone: Optional[str] = None
    # At most one is set; a doctor already implies a department.
    preferred_doctor_id: Optional[str] = None
    preferred_department_id: Optional[str] = None


class AppointmentEvent(BaseModel):
    """Audit trail: who changed what, when, and which message asked for it."""
    action: AppointmentAction
    doctor_id: str
    start: datetime
    at: datetime = Field(default_factory=utcnow)
    message_id: Optional[str] = None


class Appointment(BaseModel):
    appointment_id: str
    patient_id: str
    doctor_id: str
    start: datetime
    end: datetime
    status: AppointmentStatus = AppointmentStatus.BOOKED
    history: list[AppointmentEvent] = Field(default_factory=list)


class OfferOption(BaseModel):
    """A slot to take or, for CANCEL, an appointment to cancel."""
    doctor_id: str
    doctor_name: str
    start: datetime
    end: datetime
    appointment_id: Optional[str] = None  # CANCEL only


class AppointmentProposal(BaseModel):
    """A change the backend offers. Nothing happens until the patient confirms."""
    action: AppointmentAction
    options: list[OfferOption] = Field(default_factory=list)
    # RESCHEDULE: the appointment being moved, exactly as it was when offered.
    current: Optional[OfferOption] = None
    status: ProposalStatus = ProposalStatus.PENDING
    chosen: Optional[int] = None  # index into options
    answered_at: Optional[datetime] = None

    def label(self, option: OfferOption) -> str:
        """The button text. The chat stores exactly this when the patient presses it."""
        slot = f"{format_slot(option.start)} with {option.doctor_name}"
        return f"Cancel {slot}" if self.action == AppointmentAction.CANCEL else slot


class AppointmentRequest(BaseModel):
    """
    What the patient asked for, kept so that a short next message ("Dermatology",
    "make it 3 PM instead") can build on it by code instead of by the model.
    """
    action: AppointmentAction
    doctor_ids: list[str] = Field(default_factory=list)
    department_id: Optional[str] = None
    date: Optional[str] = None  # YYYY-MM-DD: BSON has no date-without-time type
    time: Optional[str] = None  # HH:MM
    # Not empty: the clinic asked "which department or doctor?" and suggested these.
    choices: list[str] = Field(default_factory=list)


# --- Messages ----------------------------------------------------------------

class StatusEvent(BaseModel):
    status: MessageStatus
    at: datetime = Field(default_factory=utcnow)


class FollowUp(BaseModel):
    """A chat entry after the reply: the patient's answer to an offer and the result."""
    sender: Sender
    text: str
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
    department_id: Optional[str] = None

    # The message as the AI understood it, with the earlier chat filled in.
    search_query: Optional[str] = None
    draft_response: Optional[str] = None
    clinical_reasoning: Optional[str] = None
    source_citations: list[str] = Field(default_factory=list)
    validation: Optional[ValidationResult] = None
    hitl_reason: Optional[str] = None

    # Whose queue it is in. None means every doctor sees it.
    assigned_doctor_id: Optional[str] = None
    assigned_doctor_name: Optional[str] = None

    appointment_request: Optional[AppointmentRequest] = None
    proposal: Optional[AppointmentProposal] = None
    follow_ups: list[FollowUp] = Field(default_factory=list)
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
    option: int = Field(default=0, ge=0)


class PreferenceIn(BaseModel):
    doctor_id: Optional[str] = None
    department_id: Optional[str] = None


class DepartmentIn(BaseModel):
    name: ShortText
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)] = ""
    keywords: list[ShortText] = Field(default_factory=list)


class DoctorIn(BaseModel):
    name: ShortText
    department_id: str
    profile: Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)] = ""


class DoctorPublicView(BaseModel):
    """What patients may see. Leave dates and reasons stay private."""
    doctor_id: str
    name: str
    department_id: str
    department_name: str
    profile: str
    hours: str


class DoctorAppointmentView(BaseModel):
    """A booking on the doctor's page, flagged if the doctor is no longer free then."""
    appointment_id: str
    patient_id: str
    start: datetime
    conflict: bool


class ProposalPatientView(BaseModel):
    action: AppointmentAction
    options: list[OfferOption]
    labels: list[str]  # the button text for each option
    status: ProposalStatus


class MessagePatientView(BaseModel):
    """The ONLY message shape patients receive: no draft, risk or reasoning."""
    message_id: str
    patient_id: str
    text: str
    status: MessageStatus
    assigned_doctor_name: Optional[str] = None
    final_response: Optional[str] = None
    patient_notice: Optional[str] = None
    proposal: Optional[ProposalPatientView] = None
    choices: list[str] = Field(default_factory=list)  # suggested answers to the clinic's question
    follow_ups: list[FollowUp] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_message(cls, message: Message) -> "MessagePatientView":
        view = cls.model_validate(message.model_dump(exclude={"proposal"}))
        # An offer or question the doctor hasn't approved yet is still a draft.
        if message.status in (MessageStatus.AUTO_SENT, MessageStatus.HITL_RESOLVED):
            if p := message.proposal:
                view.proposal = ProposalPatientView(
                    action=p.action, options=p.options, status=p.status,
                    labels=[p.label(o) for o in p.options])
            if message.appointment_request:
                view.choices = message.appointment_request.choices
        return view
