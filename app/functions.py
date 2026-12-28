"""
MongoDB access: clients, indexes, patients and messages. Departments, doctors,
schedules and appointments live in app/clinic.py.

Two clients on purpose: the sync one serves the LangGraph pipeline (which runs
in a worker thread); the async one (helpers prefixed `a`) serves FastAPI routes
so a slow query never blocks the event loop.
"""
import base64
import io
import re
import uuid
import zipfile
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import timedelta
from functools import lru_cache
from typing import Any, Iterator, Optional

from pymongo import AsyncMongoClient, MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError, OperationFailure

from app.config import get_settings
from app.data import (
    MAX_FILE_MB,
    MAX_FILES,
    AppointmentStatus,
    Attachment,
    Clinic,
    FileIn,
    Message,
    MessageStatus,
    Patient,
    PatientIn,
    ReviewEvent,
    StoredFile,
    utcnow,
)

NO_ID = {"_id": 0}


# --- Clients, collections, ids -----------------------------------------------

MONGO_WAIT_MS = 8000  # the screens give up after 10 seconds


@lru_cache
def get_client() -> MongoClient:
    return MongoClient(get_settings().mongodb_uri, tz_aware=True, serverSelectionTimeoutMS=MONGO_WAIT_MS)


@lru_cache
def get_async_client() -> AsyncMongoClient:
    return AsyncMongoClient(get_settings().mongodb_uri, tz_aware=True, serverSelectionTimeoutMS=MONGO_WAIT_MS)


# One database per clinic, instead of a clinic_id in every query: a query that
# forgets the filter would show one clinic the patients of another. The API sets
# the clinic from the login, the worker from the queue it takes a message from.
MAIN_CLINIC = "main"
_clinic: ContextVar[str] = ContextVar("clinic", default=MAIN_CLINIC)


def current_clinic() -> str:
    return _clinic.get()


def enter_clinic(clinic_id: str) -> None:
    """For the rest of this request."""
    _clinic.set(clinic_id)


@contextmanager
def use_clinic(clinic_id: str) -> Iterator[None]:
    token = _clinic.set(clinic_id)
    try:
        yield
    finally:
        _clinic.reset(token)


def _database() -> str:
    # The first clinic keeps the database older versions used.
    main = get_settings().mongodb_db_name
    return main if _clinic.get() == MAIN_CLINIC else f"{main}_{_clinic.get()}"


def _col(name: str):
    return get_client()[_database()][name]


def _acol(name: str):
    return get_async_client()[_database()][name]


def _shared(name: str):
    """What isn't inside a clinic: clinics, users, sessions, login attempts, workers."""
    return get_client()[get_settings().mongodb_db_name][name]


def list_clinics() -> list[Clinic]:
    found = [Clinic(**d) for d in _shared("clinics").find({}, NO_ID).sort("name", 1)]
    if MAIN_CLINIC not in {c.clinic_id for c in found}:
        found.insert(0, Clinic(clinic_id=MAIN_CLINIC, name="Main Clinic"))
    return found


def save_clinic(clinic: Clinic) -> None:
    _shared("clinics").update_one({"clinic_id": clinic.clinic_id}, {"$set": clinic.model_dump()}, upsert=True)


def new_message_id() -> str:
    return f"M{uuid.uuid4().hex[:10].upper()}"


def new_appointment_id() -> str:
    return f"A{uuid.uuid4().hex[:8].upper()}"


def new_time_off_id() -> str:
    return f"L{uuid.uuid4().hex[:8].upper()}"


def new_file_id() -> str:
    return f"F{uuid.uuid4().hex.upper()}"


def ensure_shared_indexes() -> None:
    _shared("clinics").create_index("clinic_id", unique=True)
    _shared("users").create_index("username", unique=True)
    _shared("users").create_index(  # one login per patient or doctor
        [("clinic_id", 1), ("person_id", 1)], unique=True, partialFilterExpression={"person_id": {"$exists": True}})
    _shared("sessions").create_index("token_hash", unique=True)
    # MongoDB deletes these by itself once the time in the field has passed.
    _shared("sessions").create_index("expires_at", expireAfterSeconds=0)
    _shared("login_attempts").create_index("username", unique=True)
    _shared("login_attempts").create_index("until", expireAfterSeconds=0)
    _shared("workers").create_index("at", expireAfterSeconds=24 * 3600)


def ensure_indexes() -> None:
    """For the current clinic. Idempotent. Also upgrades a database created by the first version."""
    _col("activity").create_index([("at", -1)])
    _col("patients").create_index("patient_id", unique=True)
    _col("departments").create_index("department_id", unique=True)
    _col("doctors").create_index("doctor_id", unique=True)

    appointments = _col("appointments")
    appointments.create_index("appointment_id", unique=True)
    try:
        # The real double-booking guard: even two simultaneous confirmations
        # can't both get a slot. Cancelled appointments don't hold their slot.
        appointments.create_index(
            [("doctor_id", 1), ("start", 1)],
            name="one_booking_per_slot",
            unique=True,
            partialFilterExpression={"status": AppointmentStatus.BOOKED.value},
        )
        # Nor can one patient be with two doctors at the same time.
        appointments.create_index(
            [("patient_id", 1), ("start", 1)],
            name="one_booking_per_patient_time",
            unique=True,
            partialFilterExpression={"status": AppointmentStatus.BOOKED.value},
        )
    except (DuplicateKeyError, OperationFailure) as exc:
        if getattr(exc, "code", None) != 11000 and not isinstance(exc, DuplicateKeyError):
            raise
        raise RuntimeError(
            "The database has two bookings for the same slot (the old seed script "
            "created these). Reset the demo data with: python -m app.seed --reset"
        ) from exc

    _col("files").create_index("file_id", unique=True)
    _col("files").create_index([("patient_id", 1), ("at", -1)])

    messages = _col("messages")
    messages.create_index("message_id", unique=True)
    messages.create_index([("patient_id", 1), ("created_at", -1)])
    messages.create_index([("resolved_by", 1), ("updated_at", -1)])
    # Partial: only queue items are indexed. The first version had a full index
    # under the same name, and Mongo refuses to change an index in place.
    old = messages.index_information().get("status_1")
    if old is not None and "partialFilterExpression" not in old:
        messages.drop_index("status_1")
    messages.create_index(
        "status",
        name="status_1",
        partialFilterExpression={"status": MessageStatus.HITL_PENDING.value},
    )
    messages.create_index(
        [("urgent", -1), ("created_at", 1)],
        name="ai_queue",
        partialFilterExpression={"status": MessageStatus.PENDING.value},
    )


# --- Patients ----------------------------------------------------------------

def get_patient(patient_id: str) -> Optional[Patient]:
    doc = _col("patients").find_one({"patient_id": patient_id}, NO_ID)
    return Patient(**doc) if doc else None


async def aget_patient(patient_id: str) -> Optional[Patient]:
    doc = await _acol("patients").find_one({"patient_id": patient_id}, NO_ID)
    return Patient(**doc) if doc else None


def add_patient_if_missing(patient: Patient) -> None:
    """Never overwrites: re-seeding must not wipe a saved preference."""
    _col("patients").update_one(
        {"patient_id": patient.patient_id}, {"$setOnInsert": patient.model_dump()}, upsert=True
    )


def add_patient(payload: PatientIn) -> Patient:
    for _ in range(5):  # two people registering at once would pick the same number
        numbers = [int(p.patient_id[1:]) for p in list_patients() if re.fullmatch(r"P\d+", p.patient_id)]
        patient = Patient(patient_id=f"P{max(numbers, default=0) + 1:03d}", name=payload.name, dob=str(payload.dob))
        try:
            _col("patients").insert_one(patient.model_dump())
            return patient
        except DuplicateKeyError:
            continue
    raise RuntimeError("Could not add the patient. Please try again.")


def delete_patient(patient_id: str) -> None:
    """Only for a registration that failed halfway."""
    _col("patients").delete_one({"patient_id": patient_id})


def list_patients() -> list[Patient]:
    return [Patient(**d) for d in _col("patients").find({}, NO_ID).sort("patient_id", 1)]


def set_patient_preference(
    patient_id: str, doctor_id: Optional[str], department_id: Optional[str]
) -> None:
    _col("patients").update_one({"patient_id": patient_id}, {"$set": {
        "preferred_doctor_id": doctor_id, "preferred_department_id": department_id,
    }})


def set_patient_details(patient_id: str, name: str, email: Optional[str], phone: Optional[str]) -> None:
    _col("patients").update_one(
        {"patient_id": patient_id}, {"$set": {"name": name, "email": email, "phone": phone}})


# --- Files a patient sent ----------------------------------------------------

class FileError(ValueError):
    """The patient can fix this: the text is shown to them."""


# Reserved on Windows, Markdown that could turn a name into a link, and marks that
# reverse text (they can make "gpj.exe" read as "exe.jpg").
_UNSAFE_NAME = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*\[\]`~$\u202a-\u202e\u2066-\u2069]')


def _file_type(data: bytes) -> Optional[tuple[str, tuple[str, ...]]]:
    """Content type and usual endings, from the content: a name can say anything."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", (".png",)
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", (".jpg", ".jpeg")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", (".webp",)
    if data.startswith(b"%PDF-"):
        return "application/pdf", (".pdf",)
    # Old Office files share one container; this stream is only in Word documents.
    if data.startswith(bytes.fromhex("d0cf11e0a1b11ae1")) and "WordDocument".encode("utf-16-le") in data:
        return "application/msword", (".doc",)
    if data.startswith(b"PK"):
        try:
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        except (zipfile.BadZipFile, ValueError, NotImplementedError):
            return None
        if "word/document.xml" in names and not any(n.endswith("vbaProject.bin") for n in names):  # no macros
            return "application/vnd.openxmlformats-officedocument.wordprocessingml.document", (".docx",)
    return None


def read_files(files: list[FileIn], patient_id: str, message_id: str) -> list[StoredFile]:
    if len(files) > MAX_FILES:
        raise FileError(f"Please attach at most {MAX_FILES} files to one message.")
    stored = []
    for f in files:
        name = _UNSAFE_NAME.sub("_", f.name).strip(" .")[-100:] or "file"
        try:
            data = base64.b64decode(f.data, validate=True)
        except ValueError:
            raise FileError(f"{name} did not arrive complete. Please try again.") from None
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            raise FileError(f"{name} is larger than {MAX_FILE_MB} MB.")
        found = _file_type(data)
        if found is None:
            raise FileError(f"{name} can't be used. Please send a JPG, PNG or WEBP picture, a PDF or a Word document.")
        content_type, endings = found
        if not name.lower().endswith(endings):
            name += endings[0]
        stored.append(StoredFile(file_id=new_file_id(), name=name, content_type=content_type, size=len(data),
                                 patient_id=patient_id, message_id=message_id, data=data))
    return stored


def save_files(files: list[FileIn], patient_id: str, message_id: str) -> list[Attachment]:
    """All or nothing: every file is checked before the first one is saved."""
    stored = read_files(files, patient_id, message_id)
    for f in stored:
        _col("files").insert_one(f.model_dump())
    return [Attachment(**f.model_dump()) for f in stored]


def get_file(file_id: str) -> Optional[StoredFile]:
    doc = _col("files").find_one({"file_id": file_id}, NO_ID)
    return StoredFile(**doc) if doc else None


def list_patient_files(patient_id: str) -> list[Attachment]:
    """Newest first, without the contents."""
    docs = _col("files").find({"patient_id": patient_id}, {"_id": 0, "data": 0}).sort("at", -1)
    return [Attachment(**d) for d in docs]


# --- Messages ----------------------------------------------------------------

def _update_op(
    updates: dict[str, Any], new_status: Optional[MessageStatus], event: Optional[ReviewEvent]
) -> dict:
    """The flat status and its history entry must always change together."""
    now = utcnow()
    changes = {**updates, "updated_at": now}
    pushes: dict[str, Any] = {}
    if new_status is not None:
        changes["status"] = new_status.value
        pushes["status_history"] = {"status": new_status.value, "at": now}
    if event is not None:
        pushes["review_history"] = event.model_dump()
    return {"$set": changes} | ({"$push": pushes} if pushes else {})


def insert_message(message: Message) -> None:
    _col("messages").insert_one(message.model_dump())


async def ainsert_message(message: Message) -> None:
    await _acol("messages").insert_one(message.model_dump())


def get_message(message_id: str) -> Optional[Message]:
    doc = _col("messages").find_one({"message_id": message_id}, NO_ID)
    return Message(**doc) if doc else None


async def aget_messages_for_patient(patient_id: str, limit: int = 50) -> list[Message]:
    cursor = _acol("messages").find({"patient_id": patient_id}, NO_ID)
    docs = await cursor.sort("created_at", -1).limit(limit).to_list(length=limit)
    return [Message(**d) for d in docs]


def get_recent_messages(message: Message, limit: int = 3) -> list[Message]:
    """The patient's previous messages from the last day, oldest first."""
    cursor = _col("messages").find({
        "patient_id": message.patient_id,
        "message_id": {"$ne": message.message_id},
        "created_at": {"$lte": message.created_at, "$gte": message.created_at - timedelta(days=1)},
    }, NO_ID)
    return [Message(**d) for d in cursor.sort("created_at", -1).limit(limit)][::-1]


async def aget_answered_messages(doctor_id: str, limit: int = 50) -> list[Message]:
    """What this doctor answered, latest answer first."""
    cursor = _acol("messages").find(
        {"resolved_by": doctor_id, "status": MessageStatus.HITL_RESOLVED.value}, NO_ID)
    docs = await cursor.sort("updated_at", -1).limit(limit).to_list(length=limit)
    # updated_at also moves when the patient confirms an offer. The last status
    # change is the moment the doctor answered.
    return sorted((Message(**d) for d in docs), key=lambda m: m.status_history[-1].at, reverse=True)


def update_message(
    message_id: str,
    updates: dict[str, Any],
    new_status: Optional[MessageStatus] = None,
    expected_status: Optional[MessageStatus] = None,
    event: Optional[ReviewEvent] = None,
) -> bool:
    """Returns False if the message wasn't in `expected_status` (or not found)."""
    query = {"message_id": message_id}
    if expected_status is not None:
        # Checked inside the write itself, so two doctors can't both succeed.
        query["status"] = expected_status.value
    result = _col("messages").update_one(query, _update_op(updates, new_status, event))
    return result.matched_count == 1


# --- The queue for the AI ----------------------------------------------------

LEASE = timedelta(minutes=2)  # renewed while a worker is busy with the message


def claim_next_message() -> Optional[Message]:
    """
    The next message of the current clinic: emergencies first, then the oldest.
    One atomic step, so two workers never get the same one.
    """
    now = utcnow()
    doc = _col("messages").find_one_and_update(
        {"status": MessageStatus.PENDING.value,
         "$or": [{"lease_until": None}, {"lease_until": {"$lt": now}}]},
        {"$set": {"lease_until": now + LEASE, "started_at": now}, "$inc": {"attempts": 1}},
        sort=[("urgent", -1), ("created_at", 1)], return_document=ReturnDocument.AFTER)
    return Message(**{k: v for k, v in doc.items() if k != "_id"}) if doc else None


def set_lease(message_id: str, held: bool) -> None:
    """Keep the message, or give it back so another worker can take it at once."""
    _col("messages").update_one(
        {"message_id": message_id, "status": MessageStatus.PENDING.value},
        {"$set": {"lease_until": utcnow() + LEASE if held else None}})


def count_unfinished(patient_id: str) -> int:
    return _col("messages").count_documents({"patient_id": patient_id, "status": MessageStatus.PENDING.value})
