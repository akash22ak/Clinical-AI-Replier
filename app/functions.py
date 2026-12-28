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
from datetime import timedelta
from functools import lru_cache
from typing import Any, Optional

from pymongo import AsyncMongoClient, MongoClient
from pymongo.errors import DuplicateKeyError, OperationFailure

from app.config import get_settings
from app.data import (
    MAX_FILE_MB,
    MAX_FILES,
    AppointmentStatus,
    Attachment,
    FileIn,
    Message,
    MessageStatus,
    Patient,
    ReviewEvent,
    StoredFile,
    utcnow,
)

NO_ID = {"_id": 0}


# --- Clients, collections, ids -----------------------------------------------

@lru_cache
def get_client() -> MongoClient:
    return MongoClient(get_settings().mongodb_uri, tz_aware=True)


@lru_cache
def get_async_client() -> AsyncMongoClient:
    return AsyncMongoClient(get_settings().mongodb_uri, tz_aware=True)


def _col(name: str):
    return get_client()[get_settings().mongodb_db_name][name]


def _acol(name: str):
    return get_async_client()[get_settings().mongodb_db_name][name]


def new_message_id() -> str:
    return f"M{uuid.uuid4().hex[:10].upper()}"


def new_appointment_id() -> str:
    return f"A{uuid.uuid4().hex[:8].upper()}"


def new_time_off_id() -> str:
    return f"L{uuid.uuid4().hex[:8].upper()}"


def new_file_id() -> str:
    return f"F{uuid.uuid4().hex.upper()}"


def ensure_indexes() -> None:
    """Idempotent. Also upgrades a database created by the first version."""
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


def set_patient_preference(
    patient_id: str, doctor_id: Optional[str], department_id: Optional[str]
) -> None:
    _col("patients").update_one({"patient_id": patient_id}, {"$set": {
        "preferred_doctor_id": doctor_id, "preferred_department_id": department_id,
    }})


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
