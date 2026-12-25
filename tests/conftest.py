"""Every test runs on an in-memory Mongo. No network, no real LLM calls."""
import mongomock
import pytest

from app import functions
from app.config import get_settings
from app.data import Patient


class AsyncCollection:
    """The few async methods the API uses, on top of a mongomock collection."""

    def __init__(self, col):
        self.col = col

    async def find_one(self, *a, **k):
        return self.col.find_one(*a, **k)

    async def insert_one(self, *a, **k):
        return self.col.insert_one(*a, **k)

    async def update_one(self, *a, **k):
        return self.col.update_one(*a, **k)

    def find(self, *a, **k):
        return AsyncCursor(self.col.find(*a, **k))


class AsyncCursor:
    def __init__(self, cursor):
        self.cursor = cursor

    def sort(self, *a):
        self.cursor = self.cursor.sort(*a)
        return self

    def limit(self, n):
        self.cursor = self.cursor.limit(n)
        return self

    async def to_list(self, length=None):
        return list(self.cursor)


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    # Pin the values tests rely on, whatever the developer's .env says.
    s = get_settings()
    for name, value in {
        "clinic_timezone": "Asia/Kolkata", "doctor_id": "D001", "doctor_name": "Dr. Sharma",
        "risk_hitl_min_confidence": 0.7, "emergency_number": "112",
    }.items():
        monkeypatch.setattr(s, name, value)
    return s


@pytest.fixture(autouse=True)
def db(monkeypatch):
    database = mongomock.MongoClient(tz_aware=True)["test"]
    monkeypatch.setattr(functions, "_col", lambda name: database[name])
    monkeypatch.setattr(functions, "_acol", lambda name: AsyncCollection(database[name]))
    functions.ensure_indexes()
    functions.upsert_patient(Patient(patient_id="P001", name="John Doe", dob="1995-04-10"))
    functions.upsert_patient(Patient(patient_id="P002", name="Priya Nair", dob="1988-11-02"))
    return database
