import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import api, clinic, functions
from app.clinic import AppointmentWish
from app.data import AppointmentAction, Message, MessageStatus


def make_offer(action=AppointmentAction.BOOK, patient="P001", **wish):
    return clinic.propose_appointment_change(patient, AppointmentWish(action=action, **wish))[1]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "run_workflow", lambda *a: None)
    return TestClient(api.app)  # not used as a context manager: skips startup


def waiting(mid="M1", **fields):
    functions.insert_message(Message(
        message_id=mid, patient_id="P001", text="x",
        **{"status": MessageStatus.HITL_PENDING, "draft_response": "secret draft", "clinical_reasoning": "secret", **fields}))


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
    assert respond(client, doctor="NOBODY").status_code == 404
    assert respond(client, text="  ").status_code == 422
    assert respond(client, mid="NOPE").status_code == 404
    ok = respond(client)
    assert ok.status_code == 200 and ok.json()["edited"] is False
    assert ok.json()["status_history"][-1]["status"] == "HITL_RESOLVED"
    assert respond(client, text="second doctor").status_code == 409
    assert client.get("/messages/P001").json()[0]["final_response"] == "secret draft"


def test_editing_the_reply_removes_the_offer(client):
    proposal = make_offer()
    waiting("M1", proposal=proposal)
    waiting("M2", proposal=proposal)
    assert respond(client, "M1", "Please call us").json()["proposal"] is None
    assert respond(client, "M2").json()["proposal"] is not None


def test_confirming_an_offer(client):
    proposal = make_offer()
    waiting(proposal=proposal)
    confirm = lambda who: client.post("/messages/M1/proposal", json={"patient_id": who, "accept": True})
    assert confirm("P001").status_code == 409  # not approved yet
    respond(client)
    assert confirm("P002").status_code == 409  # not their message
    assert confirm("P001").json()["proposal"]["status"] == "CONFIRMED"


def test_choosing_an_option_and_reading_it_back(client):
    waiting(proposal=make_offer(department_id="dermatology"), status=MessageStatus.AUTO_SENT)
    options = client.get("/messages/P001").json()[0]["proposal"]["options"]
    assert [o["doctor_name"] for o in options if o["appointment_id"] is None] and len(options) == 2
    r = client.post("/messages/M1/proposal", json={"patient_id": "P001", "accept": True, "option": 1})
    assert [f["sender"] for f in r.json()["follow_ups"]] == ["PATIENT", "CLINIC"]
    saved = client.get("/messages/P001").json()[0]
    assert saved["follow_ups"] == r.json()["follow_ups"] and saved["follow_ups"][0]["at"]


def test_each_doctor_answers_their_own_messages(client):
    waiting("M1", risk="LOW", assigned_doctor_id="D002", assigned_doctor_name="Dr. Meera Iyer")
    waiting("M2", risk="HIGH", assigned_doctor_id="D002", assigned_doctor_name="Dr. Meera Iyer")
    queue = lambda d: [m["message_id"] for m in client.get("/doctor/queue", params={"doctor_id": d}).json()]
    assert queue("D002") == ["M2", "M1"] and queue("D001") == ["M2"]
    assert client.get("/doctor/queue", params={"doctor_id": "D999"}).status_code == 404
    refused = respond(client, "M1", doctor="D001")
    assert refused.status_code == 403 and "Dr. Meera Iyer" in refused.json()["detail"]
    urgent = respond(client, "M2", doctor="D001").json()
    assert (urgent["resolved_by"], urgent["assigned_doctor_name"]) == ("D001", "Dr. Anil Sharma")


def test_answered_messages_stay_with_the_doctor_who_answered(client):
    answered = lambda d: [m["message_id"] for m in client.get("/doctor/answered", params={"doctor_id": d}).json()]
    waiting("M1", risk="HIGH", assigned_doctor_id="D002")
    waiting("M2", proposal=make_offer())
    waiting("M3")
    waiting("AUTO", status=MessageStatus.AUTO_SENT, resolved_by="AUTO")
    assert answered("D001") == []
    respond(client, "M2"), respond(client, "M1", text="my own words")
    client.post("/messages/M2/proposal", json={"patient_id": "P001", "accept": False})
    assert answered("D001") == ["M1", "M2"]  # by answer time, not by the patient's later click
    assert answered("D002") == []
    assert client.get("/doctor/answered", params={"doctor_id": "D999"}).status_code == 404


def test_clinic_setup_routes(client):
    assert client.post("/departments", json={"name": "Eye Care"}).json()["department_id"] == "eye-care"
    assert client.post("/departments", json={"name": "Eye Care"}).status_code == 409
    new = client.post("/doctors", json={"name": "Asha Menon", "department_id": "eye-care", "profile": ""}).json()
    path = f"/doctors/{new['doctor_id']}"
    hours = {"hours": [{"weekday": 0, "start": 9, "end": 12}]}
    assert client.put(f"{path}/schedule", json=hours).json()["schedule"] == hours
    assert client.put(f"{path}/schedule", json={"hours": [{"weekday": 0, "start": 12, "end": 9}]}).status_code == 422
    leave = {"start_date": "2099-01-01", "end_date": "2099-01-05", "reason": "private reason"}
    off = client.post(f"{path}/time-off", json=leave).json()["time_off"][0]
    assert "private reason" not in client.get("/doctors").text
    assert client.delete(f"{path}/time-off/{off['time_off_id']}").json()["time_off"] == []
    assert client.delete(f"{path}/time-off/nope").status_code == 404
    assert client.get(f"{path}/appointments").json() == []
    assert client.put(path, json={"name": "Asha M", "department_id": "eye-care", "profile": "x"}).json()["name"] == "Dr. Asha M"
    client.put(f"{path}/active/false")
    assert new["doctor_id"] not in [d["doctor_id"] for d in client.get("/doctors").json()]
    assert client.get("/doctor/queue", params={"doctor_id": new["doctor_id"]}).status_code == 403


def test_preference(client):
    put = lambda **p: client.put("/patients/P001/preference", json=p)
    assert put(doctor_id="D003").status_code == 200
    assert client.get("/patients/P001/preference").json() == {"doctor_id": "D003", "department_id": None}
    assert put(department_id="nope").status_code == 404 and put(doctor_id="D999").status_code == 404
    assert put().json() == {"doctor_id": None, "department_id": None}
    assert client.put("/patients/NOPE/preference", json={}).status_code == 404


# --- screens, talking to the real API in-process ---

@pytest.fixture
def screens(client, monkeypatch):
    def call(method, url, json=None, params=None, timeout=None):
        r = client.request(method, url.split("8000", 1)[1], json=json, params=params)
        out = requests.Response()
        out.status_code, out._content = r.status_code, r.content
        return out

    monkeypatch.setattr(api.get_settings(), "backend_base_url", "http://localhost:8000")
    monkeypatch.setattr(requests, "request", call)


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
    # It moved from the left section to the right one, with the sent answer.
    assert [s.value for s in at.subheader][:2] == ["📥 In queue", "✅ Answered"]
    assert "P001" in next(e.label for e in at.expander if e.label.startswith("✅"))
    assert "secret draft" in [t.value for t in at.text]


def test_doctor_screen_handles_already_resolved(screens, monkeypatch):
    waiting()
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    send = requests.request

    def another_doctor_is_faster(method, url, **kwargs):
        if method == "POST":
            functions.update_message("M1", {}, new_status=MessageStatus.HITL_RESOLVED)
        return send(method, url, **kwargs)

    monkeypatch.setattr(requests, "request", another_doctor_is_faster)
    button(at, "Approve").click().run()
    assert not at.exception and "already resolved" in at.warning[0].value


def open_offer(**wish):
    functions.insert_message(Message(
        message_id="M1", patient_id="P001", text="book", status=MessageStatus.AUTO_SENT,
        final_response="offer", proposal=make_offer(**wish)))
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    assert not at.exception
    return at


def shown(at):
    return [t.value for t in at.text]


def test_patient_screen_books_the_chosen_option(screens, db):
    at = open_offer(department_id="dermatology")
    button(at, "Dr. Arjun Mehta").click().run()
    assert not at.exception
    assert any(t.startswith("Yes, book") for t in shown(at)) and any(t.startswith("Booked:") for t in shown(at))
    assert db["appointments"].find_one({})["doctor_id"] == "D004"
    assert not [b for b in at.button if "Book" in b.label]


def test_patient_screen_declines(screens, db):
    at = open_offer()
    button(at, "No, thanks").click().run()
    assert shown(at)[-2:] == ["No, thanks.", "No changes were made."]
    assert db["appointments"].count_documents({}) == 0


def test_patient_screen_saves_a_preference(screens):
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    at.selectbox[0].set_value(("D003", None)).run()
    button(at, "Save preference").click().run()
    assert not at.exception and functions.get_patient("P001").preferred_doctor_id == "D003"


def test_doctor_screen_schedule_and_leave(screens):
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    at.selectbox(key="doctor_id").set_value("D005").run()
    monday = at.text_input(key="h_D005_0")
    assert monday.value == "9-12"
    monday.set_value("9 to 12")
    button(at, "Save weekly hours").click().run()
    assert "is not a time range" in at.error[0].value
    at.text_input(key="h_D005_0").set_value("8-10, 14-16")
    button(at, "Save weekly hours").click().run()
    assert not at.exception
    assert "Monday 8 AM-10 AM, 2 PM-4 PM" in clinic.format_hours(clinic.get_doctor("D005").schedule)
    button(at, "Add leave").click().run()
    assert not at.exception and len(clinic.get_doctor("D005").time_off) == 1


def test_doctor_screen_setup(screens):
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    next(t for t in at.text_input if t.label == "Name").set_value("Asha Menon")
    button(at, "Save doctor").click().run()
    assert not at.exception and clinic.get_doctor("D009").name == "Dr. Asha Menon"
    at.button(key="active_D001").click().run()  # the doctor currently selected
    assert not at.exception and clinic.get_doctor("D001").active is False
    assert at.selectbox(key="doctor_id").value == "D002"
