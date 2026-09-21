"""
Thin MongoDB connection layer. One PyMongo client, reused across the app.
"""
from functools import lru_cache

from pymongo import MongoClient
from pymongo.database import Database

from app.config import get_settings


@lru_cache
def get_client() -> MongoClient:
    settings = get_settings()
    return MongoClient(settings.mongodb_uri, tz_aware=True)

def get_db() -> Database:
    settings = get_settings()
    return get_client()[settings.mongodb_db_name]


def patients_col():
    return get_db()["patients"]


def appointments_col():
    return get_db()["appointments"]


def messages_col():
    return get_db()["messages"]


def ensure_indexes() -> None:
    """Call once at startup. Idempotent."""
    patients_col().create_index("patient_id", unique=True)
    appointments_col().create_index("appointment_id", unique=True)
    appointments_col().create_index([("doctor_id", 1), ("start", 1)])
    messages_col().create_index("message_id", unique=True)
    messages_col().create_index([("patient_id", 1), ("created_at", -1)])
    messages_col().create_index("status")
