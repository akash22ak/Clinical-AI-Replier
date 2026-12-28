"""Messages and demo data."""
from app import functions as f
from app import seed
from app.data import Message, MessageStatus


def test_status_and_history_change_together():
    f.insert_message(Message(message_id="M1", patient_id="P001", text="x"))
    f.update_message("M1", {}, new_status=MessageStatus.HITL_PENDING)
    m = f.get_message("M1")
    assert m.status == MessageStatus.HITL_PENDING
    assert [e.status for e in m.status_history] == ["PENDING", "HITL_PENDING"]


def test_seeding_again_adds_nothing_and_keeps_changes(db):
    db["doctors"].update_one({"doctor_id": "D002"}, {"$set": {"name": "Dr. Changed"}})
    f.set_patient_preference("P002", "D003", None)
    seed.seed()
    seed.seed()
    assert db["appointments"].count_documents({}) == 1
    assert (db["patients"].count_documents({}), db["doctors"].count_documents({})) == (3, 8)
    assert db["doctors"].find_one({"doctor_id": "D002"})["name"] == "Dr. Changed"
    assert f.get_patient("P002").preferred_doctor_id == "D003"
