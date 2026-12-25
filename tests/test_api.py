import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import api, functions
from app.data import AppointmentAction, Message, MessageStatus


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "run_workflow", lambda *a: None)
    return TestClient(api.app)  # not used as a context manager: skips startup


def waiting(mid="M1", **fields):
    functions.insert_message(Message(
        message_id=mid, patient_id="P001", text="x", status=MessageStatus.HITL_PENDING,
        **{"draft_response": "secret draft", "clinical_reasoning": "secret", **fields}))


def respond(client, mid="M1", text="secret draft", doctor="D001"):
    return client.post(f"/doctor/respond/{mid}", json={"doctor_id": doctor, "final_response": text})


def test_post_message(client):
    r = client.post("/messages", json={"patient_id": "P001", "text": " hi "})
    assert r.status_code == 200 and r.json()["text"] == "hi" and r.json()["patient_notice"] is None
    assert client.post("/messages", json={"patient_id": "P001", "text": " "}).status_code == 422
    assert client.post("/messages", json={"patient_id": "NOPE", "text": "hi"}).status_code == 404


def test_emergency_notice_is_immediate(client):
    r = client.post("/messages", json={"patient_id": "P001", "text": "I have chest pain"})
    assert "112" in r.json()["patient_notice"]


def test_patient_never_sees_internals(client):
    waiting()
    r = client.get("/messages/P001")
    assert r.status_code == 200 and "secret" not in r.text


def test_doctor_approve_edit_and_conflict(client):
    waiting()
    assert respond(client, doctor="NOBODY").status_code == 403
    assert respond(client, text="  ").status_code == 422
    assert respond(client, mid="NOPE").status_code == 404
    ok = respond(client)
    assert ok.status_code == 200 and ok.json()["edited"] is False
    assert ok.json()["status_history"][-1]["status"] == "HITL_RESOLVED"
    assert respond(client, text="second doctor").status_code == 409
    assert client.get("/messages/P001").json()[0]["final_response"] == "secret draft"


def test_editing_the_reply_removes_the_offer(client):
    _, proposal = functions.propose_appointment_change("P001", AppointmentAction.BOOK)
    waiting("M1", proposal=proposal)
    waiting("M2", proposal=proposal)
    assert respond(client, "M1", "Please call us").json()["proposal"] is None
    assert respond(client, "M2").json()["proposal"] is not None


def test_confirming_an_offer(client):
    _, proposal = functions.propose_appointment_change("P001", AppointmentAction.BOOK)
    waiting(proposal=proposal)
    confirm = lambda who: client.post("/messages/M1/proposal", json={"patient_id": who, "accept": True})
    assert confirm("P001").status_code == 409  # not approved yet
    respond(client)
    assert confirm("P002").status_code == 409  # not their message
    assert confirm("P001").json()["proposal"]["status"] == "CONFIRMED"


# --- screens, talking to the real API in-process ---

@pytest.fixture
def screens(client, monkeypatch):
    def call(method):
        def _call(url, json=None, timeout=None):
            r = client.request(method, url.split("8000", 1)[1], json=json)
            out = requests.Response()
            out.status_code, out._content = r.status_code, r.content
            return out
        return _call
    monkeypatch.setattr(api.get_settings(), "backend_base_url", "http://localhost:8000")
    monkeypatch.setattr(requests, "get", call("GET"))
    monkeypatch.setattr(requests, "post", call("POST"))


def button(at, label):
    return next(b for b in at.button if label in b.label)


def test_doctor_screen_survives_a_crashed_message(screens):
    """Regression: a message without a risk score broke the whole queue."""
    waiting("M1", draft_response=None, hitl_reason="Automated processing failed")
    waiting("M2", risk="LOW", risk_confidence=0.5)
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    assert not at.exception
    assert button(at, "Approve").disabled          # nothing to send yet
    button(at, "Skip").click().run()
    button(at, "Approve").click().run()
    assert not at.exception and at.success[0].value == "Sent."
    assert functions.get_message("M2").status == MessageStatus.HITL_RESOLVED


def test_doctor_screen_handles_already_resolved(screens, monkeypatch):
    waiting()
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    send = requests.post

    def another_doctor_is_faster(*args, **kwargs):
        functions.update_message("M1", {}, new_status=MessageStatus.HITL_RESOLVED)
        return send(*args, **kwargs)

    monkeypatch.setattr(requests, "post", another_doctor_is_faster)
    button(at, "Approve").click().run()
    assert not at.exception and "already resolved" in at.warning[0].value


def test_patient_screen_books_an_offer(screens, db):
    _, proposal = functions.propose_appointment_change("P001", AppointmentAction.BOOK)
    functions.insert_message(Message(message_id="M1", patient_id="P001", text="book",
                                     status=MessageStatus.AUTO_SENT, final_response="offer",
                                     proposal=proposal))
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    assert not at.exception
    button(at, "Book this time").click().run()
    assert not at.exception and "Booked" in at.success[0].value
    assert db["appointments"].count_documents({}) == 1
