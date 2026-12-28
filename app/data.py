"""
All schemas and enums: the single source of truth for data shapes. API, DB
layer and graph import from here rather than passing ad-hoc dicts around.
"""
import re
from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Annotated, Optional

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    EmailStr,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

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


class Priority(StrEnum):
    URGENT = "URGENT"    # high risk, not assessed, or escalated: shown to every doctor
    SOON = "SOON"        # a doctor's judgment is needed
    ROUTINE = "ROUTINE"


class ReviewAction(StrEnum):
    APPROVE = "APPROVE"    # sent as drafted
    EDIT = "EDIT"          # sent with the doctor's own words
    REJECT = "REJECT"      # draft thrown away, the message still needs an answer
    ESCALATE = "ESCALATE"
    ASSIGN = "ASSIGN"


class Role(StrEnum):
    PATIENT = "PATIENT"
    DOCTOR = "DOCTOR"
    ADMIN = "ADMIN"  # runs the clinic, but doesn't read patient messages


class Sender(StrEnum):
    PATIENT = "PATIENT"
    CLINIC = "CLINIC"


# --- Clinic structure --------------------------------------------------------

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


def _only_a_name(name: str) -> str:
    """Names are shown to other people, and the screens read Markdown: a "name" could load a picture from anywhere."""
    if re.search(r"[<>\[\]*_`#$~|:@/\\{}]", name):
        raise ValueError("please use only letters, spaces, dots, hyphens and apostrophes in the name")
    return name


PersonName = Annotated[ShortText, AfterValidator(_only_a_name)]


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
    ehr_id: Optional[str] = None  # this patient's record in the external EHR


class PatientIn(BaseModel):
    name: PersonName
    dob: date

    @model_validator(mode="after")
    def _born(self) -> "PatientIn":
        if not date(1900, 1, 1) <= self.dob <= utcnow().date():
            raise ValueError("please check the date of birth")
        return self


class PatientStaffView(BaseModel):
    patient_id: str
    name: str
    dob: str
    email: Optional[str] = None
    phone: Optional[str] = None
    ehr_id: Optional[str] = None


class EhrLinkIn(BaseModel):
    ehr_id: Annotated[str, StringConstraints(strip_whitespace=True, max_length=64)] = ""  # empty: unlink


class HealthRecord(BaseModel):
    """From the external EHR. For doctors only: never given to the AI."""
    name: str
    dob: str
    conditions: list[str]
    medications: list[str]
    allergies: list[str]
    incomplete: bool = False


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


class ReviewEvent(BaseModel):
    """Audit trail of the review: who did what, and why. Never shown to patients."""
    action: ReviewAction
    by_name: str  # a doctor, or "The system"
    by: Optional[str] = None  # doctor_id
    to_name: Optional[str] = None  # ASSIGN: the doctor; ESCALATE: the department
    note: str = ""
    draft: Optional[str] = None  # REJECT: the draft that was thrown away
    at: datetime = Field(default_factory=utcnow)


class ValidationResult(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)


MAX_FILES, MAX_FILE_MB = 5, 10  # per message; a MongoDB document holds at most 16 MB


class Attachment(BaseModel):
    """A file the patient sent. Its content is in the `files` collection."""
    file_id: str
    name: str
    content_type: str
    size: int
    at: datetime = Field(default_factory=utcnow)


class StoredFile(Attachment):
    patient_id: str
    message_id: str
    data: bytes


class Message(BaseModel):
    message_id: str
    patient_id: str
    text: str  # empty if the patient sent only files
    attachments: list[Attachment] = Field(default_factory=list)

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
    escalated: bool = False
    review_history: list[ReviewEvent] = Field(default_factory=list)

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

    # The queue for the AI: a PENDING message is a job. A worker holds it with a
    # lease, so if the worker dies another one takes over.
    urgent: bool = False  # emergency wording: goes first
    attempts: int = 0
    lease_until: Optional[datetime] = None
    started_at: Optional[datetime] = None
    timings: dict[str, float] = Field(default_factory=dict)  # seconds per step

    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Audience(StrEnum):
    """Who sees a waiting message besides its own doctor."""
    NOBODY = "NOBODY"
    DEPARTMENT = "DEPARTMENT"
    EVERYONE = "EVERYONE"


class QueueItem(Message):
    """A waiting message with its place in the queue, worked out when it is read."""
    priority: Priority
    due_at: datetime
    overdue: bool
    shared_with: Audience


# --- Review rules ------------------------------------------------------------

# Every other intent always goes to a doctor. The clinic can't switch that off.
OPTIONAL_REVIEW = (Intent.SCHEDULING, Intent.CANCELLATION, Intent.CLINIC_INFORMATION, Intent.GENERAL_QUERY)


class ReviewRules(BaseModel):
    """What the clinic can decide about the review. It can only make it stricter."""
    review_intents: list[Intent] = Field(default_factory=list)  # also need a doctor
    # Time to answer. Urgent counts day and night, the others only clinic hours.
    urgent_minutes: int = Field(default=15, ge=1, le=24 * 60)
    soon_minutes: int = Field(default=4 * 60, ge=30, le=7 * 24 * 60)
    routine_minutes: int = Field(default=8 * 60, ge=30, le=7 * 24 * 60)
    share_overdue: bool = True  # show overdue messages to every doctor

    @model_validator(mode="after")
    def _sensible(self) -> "ReviewRules":
        if not self.urgent_minutes <= self.soon_minutes <= self.routine_minutes:
            raise ValueError("urgent messages need the shortest time and routine ones the longest")
        if not set(self.review_intents) <= set(OPTIONAL_REVIEW):
            raise ValueError("the other kinds of message always go to a doctor")
        return self


# --- API input / output ------------------------------------------------------

NonBlankText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class FileIn(BaseModel):
    """Checked in functions.read_files: an error made here would send the whole file back."""
    name: str
    data: str  # base64


# patient_id and doctor_id below are filled in by the API from the login. Whatever
# a request says there is overwritten.

class MessageIn(BaseModel):
    patient_id: str = ""
    text: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""
    files: list[FileIn] = Field(default_factory=list)

    @model_validator(mode="after")
    def _not_empty(self) -> "MessageIn":
        if not self.text and not self.files:
            raise ValueError("write a message or attach a file")
        return self


class DoctorRespondIn(BaseModel):
    doctor_id: str = ""
    final_response: NonBlankText


ReasonText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class RejectIn(BaseModel):
    doctor_id: str = ""
    reason: ReasonText


class EscalateIn(BaseModel):
    doctor_id: str = ""
    reason: ReasonText
    warn_patient: bool = True  # show the fixed emergency notice


class AssignIn(BaseModel):
    doctor_id: str = ""
    to_doctor_id: str
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)] = ""


class ProposalReplyIn(BaseModel):
    patient_id: str = ""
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
    name: PersonName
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
    attachments: list[Attachment] = Field(default_factory=list)
    status: MessageStatus
    assigned_doctor_name: Optional[str] = None
    final_response: Optional[str] = None
    patient_notice: Optional[str] = None
    proposal: Optional[ProposalPatientView] = None
    choices: list[str] = Field(default_factory=list)  # suggested answers to the clinic's question
    follow_ups: list[FollowUp] = Field(default_factory=list)
    created_at: datetime
    answered_at: Optional[datetime] = None
    updated_at: datetime

    @classmethod
    def from_message(cls, message: Message) -> "MessagePatientView":
        view = cls.model_validate(message.model_dump(exclude={"proposal"}))
        # An offer or question the doctor hasn't approved yet is still a draft.
        if message.status in (MessageStatus.AUTO_SENT, MessageStatus.HITL_RESOLVED):
            view.answered_at = message.status_history[-1].at
            if p := message.proposal:
                view.proposal = ProposalPatientView(
                    action=p.action, options=p.options, status=p.status,
                    labels=[p.label(o) for o in p.options])
            if message.appointment_request:
                view.choices = message.appointment_request.choices
        return view


# --- Clinics, logins and the activity log ------------------------------------

class Clinic(BaseModel):
    """Each clinic has its own database; only this list and the logins are shared."""
    clinic_id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9]{2,20}$")]
    name: ShortText


Username = Annotated[str, StringConstraints(
    strip_whitespace=True, to_lower=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{2,39}$")]


class Account(BaseModel):
    """A login, without its password."""
    username: str
    name: str
    role: Role
    clinic_id: str
    person_id: Optional[str] = None  # patient_id or doctor_id
    active: bool = True
    must_change_password: bool = False
    demo: bool = False  # made by app.seed, with the printed password
    last_login_at: Optional[datetime] = None
    notifications_seen_at: Optional[datetime] = None
    notifications_cleared_at: Optional[datetime] = None


class User(Account):
    password_hash: str


class LoginIn(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


class RegisterIn(PatientIn):
    clinic_id: str
    username: Username
    password: str = Field(max_length=200)


class PasswordIn(BaseModel):
    old_password: str = Field(max_length=200)
    new_password: str = Field(max_length=200)


class Profile(BaseModel):
    """What "Edit profile" shows. Only the parts that exist for this role are filled in."""
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    dob: Optional[str] = None
    about: Optional[str] = None
    department_name: Optional[str] = None


class ProfileIn(BaseModel):
    """
    Not the date of birth (health records are matched by it) and not the
    department (messages are routed by it): only an admin decides those.
    """
    name: PersonName
    email: Optional[EmailStr] = None
    phone: Optional[str] = Field(default=None, max_length=30)
    about: Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)] = ""

    @field_validator("email", "phone", mode="before")
    @classmethod
    def _empty_is_none(cls, value):
        return (value.strip() or None) if isinstance(value, str) else value

    @field_validator("phone")
    @classmethod
    def _looks_like_a_phone(cls, value: Optional[str]) -> Optional[str]:
        if value and not (re.fullmatch(r"\+?[\d ()-]+", value) and 6 <= len(re.sub(r"\D", "", value)) <= 15):
            raise ValueError("please check the phone number")
        return value


class AccountIn(BaseModel):
    role: Role
    username: Username
    person_id: Optional[str] = None  # an existing patient or doctor
    name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)] = ""  # ADMIN only


class Session(BaseModel):
    token: str
    user: Account
    clinic_name: str


class Notification(BaseModel):
    at: datetime
    text: str
    unread: bool = False


class SeenIn(BaseModel):
    until: AwareDatetime


class NewPassword(BaseModel):
    """Shown to the admin once."""
    username: str
    password: str


class Person(BaseModel):
    role: Role
    person_id: str
    name: str


class AccountList(BaseModel):
    accounts: list[Account]
    without_login: list[Person]


class Activity(BaseModel):
    at: datetime = Field(default_factory=utcnow)
    username: str
    name: str = ""
    role: Optional[Role] = None
    action: str
    target: str = ""
    ok: bool = True


class WorkerView(BaseModel):
    worker_id: str
    threads: int
    busy: int


class SystemStatus(BaseModel):
    waiting_for_ai: int
    longest_wait_seconds: float
    with_doctors: int
    overdue: int
    processed_today: int   # in the last 24 hours
    answered_by_ai: int
    average_seconds: Optional[float] = None
    step_seconds: dict[str, float] = Field(default_factory=dict)
    workers: list[WorkerView] = Field(default_factory=list)
