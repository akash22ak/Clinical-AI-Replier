"""
CRUD operations. Kept as plain functions (not a repository class) since the
demo only ever has one Mongo connection -- no need for the extra ceremony.

Every function takes/returns plain dicts at the boundary (what pymongo wants)
but callers are expected to validate with the Pydantic schemas before/after.
"""
from datetime import datetime, timezone
from typing import Optional

from app.db.mongo import appointments_col, messages_col, patients_col
from app.models.schemas import Message, MessageStatus


# ---------------------------------------------------------------------------
# Patients
# ---------------------------------------------------------------------------

def get_patient(patient_id: str) -> Optional[dict]:
    return patients_col().find_one({"patient_id": patient_id}, {"_id": 0})


def upsert_patient(patient: dict) -> None:
    patients_col().update_one(
        {"patient_id": patient["patient_id"]}, {"$set": patient}, upsert=True
    )


# ---------------------------------------------------------------------------
# Appointments
# ---------------------------------------------------------------------------

def insert_appointment(appointment: dict) -> None:
    appointments_col().insert_one(appointment)


def get_appointments_for_doctor(doctor_id: str, day_start: datetime, day_end: datetime) -> list[dict]:
    cursor = appointments_col().find(
        {
            "doctor_id": doctor_id,
            "status": "BOOKED",
            "start": {"$gte": day_start, "$lt": day_end},
        },
        {"_id": 0},
    )
    return list(cursor)


def get_appointment_for_patient(patient_id: str) -> Optional[dict]:
    """Most recent upcoming booked appointment for this patient, if any."""
    return appointments_col().find_one(
        {"patient_id": patient_id, "status": "BOOKED"},
        {"_id": 0},
        sort=[("start", 1)],
    )


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

def insert_message(message: Message) -> None:
    messages_col().insert_one(message.model_dump())


def update_message(message_id: str, updates: dict) -> None:
    updates["updated_at"] = datetime.now(timezone.utc)
    messages_col().update_one({"message_id": message_id}, {"$set": updates})


def get_message(message_id: str) -> Optional[dict]:
    return messages_col().find_one({"message_id": message_id}, {"_id": 0})


def get_messages_for_patient(patient_id: str, limit: int = 50) -> list[dict]:
    cursor = messages_col().find(
        {"patient_id": patient_id}, {"_id": 0}
    ).sort("created_at", -1).limit(limit)
    return list(cursor)


def get_hitl_queue() -> list[dict]:
    cursor = messages_col().find(
        {"status": MessageStatus.HITL_PENDING}, {"_id": 0}
    ).sort("created_at", 1)
    return list(cursor)
