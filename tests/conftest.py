"""Every test runs on an in-memory Mongo. No network, no real LLM calls."""
import mongomock
import pytest

from app import auth, functions, seed
from app.config import get_settings


class AsyncClient:
    """The few async methods the API uses, on top of a mongomock client."""

    def __init__(self, client):
        self.client = client

    def __getitem__(self, database):
        client = self.client

        class Database:
            def __getitem__(self, name):
                return AsyncCollection(client[database][name])

        return Database()


class AsyncCollection:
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
        "clinic_timezone": "Asia/Kolkata", "mongodb_db_name": "test",
        "risk_hitl_min_confidence": 0.7,
        "intent_hitl_min_confidence": 0.6, "rerank_enabled": True, "emergency_number": "112",
        "demo_password": "demo-password", "allow_registration": True, "session_hours": 12,
        "ehr_base_url": "", "ehr_token": "",
    }.items():
        monkeypatch.setattr(s, name, value)
    monkeypatch.setattr(auth, "COST", 2)  # real password hashing is slow on purpose
    auth._nobody.cache_clear()
    return s


@pytest.fixture(autouse=True)
def db(monkeypatch, settings):  # settings first: it pins the database name
    """The seeded departments, doctors and patients, with no appointments."""
    client = mongomock.MongoClient(tz_aware=True)
    monkeypatch.setattr(functions, "get_client", lambda: client)
    monkeypatch.setattr(functions, "get_async_client", lambda: AsyncClient(client))
    seed.seed()
    client["test"]["appointments"].delete_many({})
    return client["test"]
