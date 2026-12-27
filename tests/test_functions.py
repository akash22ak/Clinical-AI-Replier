"""Messages, queue order and the queue-visibility rule."""
import asyncio
from datetime import timedelta

import pytest

from app import functions as f
from app import seed
from app.data import Message, MessageStatus, RiskLevel, utcnow


def test_status_and_history_change_together():
    f.insert_message(Message(message_id="M1", patient_id="P001", text="x"))
    f.update_message("M1", {}, new_status=MessageStatus.HITL_PENDING)
    m = f.get_message("M1")
    assert m.status == MessageStatus.HITL_PENDING
    assert [e.status for e in m.status_history] == ["PENDING", "HITL_PENDING"]


def test_queue_is_most_urgent_then_oldest():
    base = utcnow()
    make = lambda i, risk, age: Message(message_id=i, patient_id="P001", text="x", risk=risk,
                                        created_at=base - timedelta(hours=age))
    msgs = [make("low", RiskLevel.LOW, 9), make("high", RiskLevel.HIGH, 1),
            make("med", RiskLevel.MEDIUM, 5), make("crashed", None, 2)]
    assert [m.message_id for m in sorted(msgs, key=f.queue_order)] == ["crashed", "high", "med", "low"]


@pytest.mark.parametrize("assigned,risk,seen", [
    ("D001", "LOW", True), ("D002", "LOW", False), ("D002", "MEDIUM", False),
    ("D002", "HIGH", True), ("D002", None, True), (None, "LOW", True),
])
def test_each_doctor_sees_own_urgent_and_unassigned_messages(assigned, risk, seen):
    m = Message(message_id="M1", patient_id="P001", text="x", risk=risk,
                assigned_doctor_id=assigned, status=MessageStatus.HITL_PENDING)
    f.insert_message(m)
    assert f.visible_to(m, "D001") is seen
    assert bool(asyncio.run(f.aget_hitl_queue("D001"))) is seen  # the query agrees


def test_seeding_again_adds_nothing_and_keeps_changes(db):
    db["doctors"].update_one({"doctor_id": "D002"}, {"$set": {"name": "Dr. Changed"}})
    f.set_patient_preference("P002", "D003", None)
    seed.seed()
    seed.seed()
    assert db["appointments"].count_documents({}) == 1
    assert (db["patients"].count_documents({}), db["doctors"].count_documents({})) == (3, 8)
    assert db["doctors"].find_one({"doctor_id": "D002"})["name"] == "Dr. Changed"
    assert f.get_patient("P002").preferred_doctor_id == "D003"
