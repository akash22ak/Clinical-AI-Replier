import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import api, clinic, functions
from app.clinic import AppointmentWish
from app.data import AppointmentAction, Message, MessageStatus


def make_offer(action=AppointmentAction.BOOK, patient="P001", department_id="general-medicine", **wish):
    return clinic.propose_appointment_change(
        patient, AppointmentWish(action=action, department_id=department_id, **wish)).proposal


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
    label = button(at, "Dr. Arjun Mehta").label
    button(at, "Dr. Arjun Mehta").click().run()
    assert not at.exception
    # The chat shows the option exactly as it was on the button.
    assert label in shown(at) and any(t.startswith("Booked:") for t in shown(at))
    assert db["appointments"].find_one({})["doctor_id"] == "D004"
    assert not [b for b in at.button if "Dr. " in b.label]


def test_patient_screen_declines(screens, db):
    at = open_offer()
    button(at, "No, thanks").click().run()
    assert shown(at)[-2:] == ["No, thanks", "No changes were made."]
    assert db["appointments"].count_documents({}) == 0


def test_patient_screen_saves_a_preference(screens):
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    at.selectbox[0].set_value(("D003", None)).run()
    button(at, "Save preference").click().run()
    assert not at.exception and functions.get_patient("P001").preferred_doctor_id == "D003"


def test_patient_screen_shows_the_question_with_its_choices(screens):
    ask = lambda mid: functions.insert_message(Message(
        message_id=mid, patient_id="P001", text="appointment please", status=MessageStatus.AUTO_SENT,
        final_response="Which one?", appointment_request={"action": "BOOK", "choices": ["Dermatology"]}))
    ask("M1"), ask("M2")
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    assert [b.label for b in at.button].count("Dermatology") == 1  # only for the latest question
    button(at, "Dermatology").click().run()
    assert not at.exception and shown(at)[0] == "Dermatology"      # sent word for word
    assert "Dermatology" not in [b.label for b in at.button]


def test_doctor_edit_removes_the_choices(client):
    fields = dict(appointment_request={"action": "BOOK", "choices": ["Dermatology"]})
    waiting("M1", **fields)
    waiting("M2", **fields)
    choices = lambda: {m["message_id"]: m["choices"] for m in client.get("/messages/P001").json()}
    assert choices() == {"M1": [], "M2": []}  # not approved yet
    respond(client, "M1"), respond(client, "M2", "Please call us")
    assert choices() == {"M1": ["Dermatology"], "M2": []}


def test_doctor_screen_leave(screens):
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    assert [t.label for t in at.tabs] == ["Messages", "Appointments", "Leave", "Doctors", "Departments"]
    at.selectbox(key="doctor_id").set_value("D005").run()
    assert "No leave applied." in [i.value for i in at.info]
    assert not at.date_input  # the form only opens with the plus button
    at.button(key="add_Leave").click().run()
    assert not at.exception and [d.label for d in at.date_input] == ["First day", "Last day"]
    next(t for t in at.text_input if t.label.startswith("Reason")).set_value("Conference")
    # A browser reruns only the pop-up. AppTest reruns the page, so keep the pop-up open.
    at.button(key="add_Leave").click()
    button(at, "Apply").click().run()
    assert not at.exception and at.success[0].value == "Leave added."
    leave, = clinic.get_doctor("D005").time_off
    assert leave.start_date == leave.end_date and "Conference" in shown(at)
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    at.selectbox(key="doctor_id").set_value("D005").run()
    button(at, "Remove").click().run()
    assert not at.exception and clinic.get_doctor("D005").time_off == []


def in_popup(opener, **values):
    """Open a pop-up on a fresh page, fill it in and press Save."""
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    at.button(key=opener).click().run()
    assert not at.exception
    for label, value in values.items():
        next(t for t in at.text_input if t.label == label).set_value(value)
    at.button(key=opener).click()  # a browser reruns only the pop-up, AppTest the whole page
    button(at, "Save").click().run()
    assert not at.exception
    return at


def test_doctor_screen_adds_and_edits_doctors(screens):
    at = in_popup("add_Doctors", Name="Asha Menon")
    assert at.success[0].value == "Doctor saved." and clinic.get_doctor("D009").name == "Dr. Asha Menon"
    at = in_popup("add_Doctors", Name="Dr Asha Menon")
    assert "already works here" in at.error[0].value       # the pop-up explains, and stays open
    in_popup("edit_D009", **{"Short profile": "Eye specialist"})
    assert clinic.get_doctor("D009").profile == "Eye specialist" and clinic.get_doctor("D009").name == "Dr. Asha Menon"


def test_doctor_screen_adds_a_department(screens):
    at = in_popup("add_Departments", Name="Eye Care", **{"Words patients use, separated by commas": "eye, vision"})
    assert at.success[0].value == "Department added."
    assert next(d for d in clinic.list_departments() if d.name == "Eye Care").keywords == ["eye", "vision"]
    assert any("Eye Care" in m.value and "no doctors yet" in m.value for m in at.markdown)


def test_doctor_screen_deactivates_the_selected_doctor(screens):
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    at.button(key="active_D001").click().run()
    assert not at.exception and clinic.get_doctor("D001").active is False
    assert at.selectbox(key="doctor_id").value == "D002"
