"""
MongoDB access: clients, indexes, patients and messages. Departments, doctors,
schedules and appointments live in app/clinic.py.

Two clients on purpose: the sync one serves the LangGraph pipeline (which runs
in a worker thread); the async one (helpers prefixed `a`) serves FastAPI routes
so a slow query never blocks the event loop.
"""
import uuid
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Optional

from pymongo import AsyncMongoClient, MongoClient
from pymongo.errors import DuplicateKeyError, OperationFailure

from app.config import get_settings
from app.data import AppointmentStatus, Message, MessageStatus, Patient, RiskLevel, utcnow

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


# --- Messages ----------------------------------------------------------------

def _update_op(updates: dict[str, Any], new_status: Optional[MessageStatus]) -> dict:
    """The flat status and its history entry must always change together."""
    now = utcnow()
    changes = {**updates, "updated_at": now}
    op: dict[str, Any] = {"$set": changes}
    if new_status is not None:
        changes["status"] = new_status.value
        op["$push"] = {"status_history": {"status": new_status.value, "at": now}}
    return op


def insert_message(message: Message) -> None:
    _col("messages").insert_one(message.model_dump())


async def ainsert_message(message: Message) -> None:
    await _acol("messages").insert_one(message.model_dump())


def get_message(message_id: str) -> Optional[Message]:
    doc = _col("messages").find_one({"message_id": message_id}, NO_ID)
    return Message(**doc) if doc else None


async def aget_message(message_id: str) -> Optional[Message]:
    doc = await _acol("messages").find_one({"message_id": message_id}, NO_ID)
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


def queue_order(message: Message) -> tuple[int, datetime]:
    """Most urgent first, then longest waiting. Unknown risk counts as urgent."""
    rank = {RiskLevel.HIGH: 0, None: 0, RiskLevel.MEDIUM: 1, RiskLevel.LOW: 2}
    return rank[message.risk], message.created_at


def visible_to(message: Message, doctor_id: str) -> bool:
    """
    A doctor sees their own messages, plus everything urgent or unassigned: an
    emergency must not wait for one particular doctor to come online.
    """
    return message.assigned_doctor_id in (doctor_id, None) or message.risk in (RiskLevel.HIGH, None)


async def aget_hitl_queue(doctor_id: str) -> list[Message]:
    cursor = _acol("messages").find(
        {
            "status": MessageStatus.HITL_PENDING.value,
            # The same rule as visible_to(), as a query.
            "$or": [
                {"assigned_doctor_id": {"$in": [doctor_id, None]}},
                {"risk": {"$in": [RiskLevel.HIGH.value, None]}},
            ],
        },
        NO_ID,
    )
    docs = await cursor.to_list(length=None)
    return sorted((Message(**d) for d in docs), key=queue_order)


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
) -> bool:
    """Returns False if the message wasn't in `expected_status` (or not found)."""
    query = {"message_id": message_id}
    if expected_status is not None:
        query["status"] = expected_status.value
    result = _col("messages").update_one(query, _update_op(updates, new_status))
    return result.matched_count == 1


async def aupdate_message(
    message_id: str,
    updates: dict[str, Any],
    new_status: Optional[MessageStatus] = None,
    expected_status: Optional[MessageStatus] = None,
) -> bool:
    query = {"message_id": message_id}
    if expected_status is not None:
        # Checked inside the write itself, so two doctors can't both succeed.
        query["status"] = expected_status.value
    result = await _acol("messages").update_one(query, _update_op(updates, new_status))
    return result.matched_count == 1
