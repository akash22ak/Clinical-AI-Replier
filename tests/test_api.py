from datetime import timedelta

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import api, clinic, functions
from app.clinic import AppointmentWish
from app.data import AppointmentAction, Message, MessageStatus, utcnow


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
    assert button(at, "Send answer").disabled      # nothing to send yet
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
    assert shown(at) == ["No changes were made.", "No, thanks", "book"]  # newest first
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
    assert [t.label for t in at.tabs] == ["Messages", "Appointments", "Leave", "Doctors", "Departments", "Review rules"]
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


# --- Milestone 4 ---

def test_reject_escalate_and_assign_routes(client):
    waiting(risk="LOW", intent="GENERAL_QUERY", assigned_doctor_id="D001")
    post = lambda what, **body: client.post(f"/doctor/{what}/M1", json={"doctor_id": "D001", **body})
    assert post("reject", reason=" ").status_code == 422 and post("escalate").status_code == 422
    assert post("reject", reason="Wrong information").json()["draft_response"] is None
    assert post("assign", to_doctor_id="D001").status_code == 409
    assert "112" in post("escalate", reason="private remark").json()["patient_notice"]
    assert post("assign", to_doctor_id="D002", note="private remark").json()["assigned_doctor_id"] == "D002"
    item, = client.get("/doctor/queue", params={"doctor_id": "D005"}).json()
    assert (item["priority"], item["overdue"], len(item["review_history"])) == ("URGENT", False, 3)
    seen = client.get("/messages/P001")
    assert "private remark" not in seen.text and "Wrong information" not in seen.text and "secret" not in seen.text
    assert seen.json()[0]["assigned_doctor_name"] == "Dr. Meera Iyer" and "112" in seen.json()[0]["patient_notice"]


def test_review_rules_routes(client):
    rules = client.get("/review-rules").json()
    assert client.put("/review-rules", json=rules | {"review_intents": ["SCHEDULING"]}).status_code == 200
    assert client.get("/review-rules").json()["review_intents"] == ["SCHEDULING"]
    assert client.put("/review-rules", json=rules | {"review_intents": ["SYMPTOM_ESCALATION"]}).status_code == 422


def ago(minutes):
    return utcnow() - timedelta(minutes=minutes)


def test_patient_screen_is_newest_first(screens):
    """The user's example: an appointment, then Dermatology, then No, thanks."""
    def said(mid, text, reply, minutes, **fields):
        functions.insert_message(Message(
            message_id=mid, patient_id="P001", text=text, final_response=reply, created_at=ago(minutes),
            status=MessageStatus.AUTO_SENT, status_history=[{"status": "AUTO_SENT", "at": ago(minutes - 0.5)}], **fields))

    said("M1", "I want an appointment", "Which department?", 30)
    said("M2", "Dermatology", "These times are open", 20, follow_ups=[
        {"sender": "PATIENT", "text": "No, thanks", "at": ago(10)}, {"sender": "CLINIC", "text": "No changes were made.", "at": ago(10)}])
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    assert not at.exception
    assert shown(at) == ["No changes were made.", "No, thanks", "Dermatology", "I want an appointment"]
    everything = [e.value for e in at.main if e.type in ("text", "markdown")] or [
        e.value for e in [*at.text, *at.markdown]]
    assert "Which department?" in everything and "These times are open" in everything
    assert "In reply to:" not in [c.value for c in at.caption]


def test_patient_screen_a_late_answer_comes_on_top_with_its_question(screens):
    functions.insert_message(Message(
        message_id="M1", patient_id="P001", text="Can you renew my Lipitor?", final_response="Renewed", created_at=ago(60),
        status=MessageStatus.HITL_RESOLVED, status_history=[{"status": "HITL_RESOLVED", "at": ago(1)}]))
    functions.insert_message(Message(message_id="M2", patient_id="P001", text="hello?", created_at=ago(30),
                                     patient_notice="Call 112"))
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    assert not at.exception and "In reply to:" in [c.value for c in at.caption]
    assert shown(at) == ["Can you renew my Lipitor?", "hello?", "Can you renew my Lipitor?"]
    assert [e.value for e in at.error] == ["Call 112"]  # on top while nobody has answered


def queue_action(label, submit, fill=lambda at: None):
    """Open one of the pop-ups for the waiting message, fill it in and submit it."""
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    assert not at.exception
    button(at, label).click().run()
    fill(at)
    button(at, label).click()  # a browser reruns only the pop-up, AppTest the whole page
    next(b for b in at.button if b.label == submit).click().run()
    assert not at.exception
    return at


def test_doctor_screen_rejects_a_draft_and_answers(screens):
    waiting(risk="LOW", intent="GENERAL_QUERY")
    at = queue_action("Reject", "Reject draft")
    assert "Draft rejected" in at.success[0].value and functions.get_message("M1").draft_response is None
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    assert at.text_area[0].value == "" and button(at, "Send answer").disabled and button(at, "Reject").disabled
    assert any("rejected the draft: Wrong information" in t for t in shown(at))
    at.text_area[0].set_value("My own answer").run()
    button(at, "Send answer").click().run()
    assert functions.get_message("M1").final_response == "My own answer"


def test_doctor_screen_escalates(screens):
    waiting(risk="LOW", intent="GENERAL_QUERY")
    at = queue_action("Escalate", "Make it urgent")
    assert "say why" in at.error[0].value and not functions.get_message("M1").escalated
    fill = lambda at: next(t for t in at.text_input if t.label == "Why is it urgent?").set_value("sounds serious")
    queue_action("Escalate", "Make it urgent", fill)
    assert functions.get_message("M1").escalated
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    assert any("🔴 Urgent" in m.value for m in at.markdown) and button(at, "Escalate").disabled


def test_doctor_screen_hands_over_and_takes_over(screens):
    waiting(risk="LOW", intent="GENERAL_QUERY", assigned_doctor_id="D001")
    pick = lambda at: next(s for s in at.selectbox if s.label == "Doctor" and s.key != "doctor_id").set_value("D003")
    at = queue_action("Hand over", "Hand over", pick)
    waiting("M2", risk="HIGH", assigned_doctor_id="D002")
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    button(at, "Take over").click().run()
    assert not at.exception and functions.get_message("M2").assigned_doctor_id == "D001"


def test_doctor_screen_review_rules(screens):
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    at.multiselect[0].set_value(["SCHEDULING"])
    at.number_input[0].set_value(5)
    at.number_input[1].set_value(2.5)
    next(b for b in at.button if b.label == "Update rules").click().run()
    rules = clinic.get_review_rules()
    assert not at.exception and at.success[0].value == "Review rules saved."
    assert (rules.review_intents, rules.urgent_minutes, rules.soon_minutes) == (["SCHEDULING"], 5, 150)
