import base64
from datetime import timedelta

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import api, auth, clinic, functions
from app.clinic import AppointmentWish
from app.data import AppointmentAction, Message, MessageStatus, utcnow


def make_offer(action=AppointmentAction.BOOK, patient="P001", department_id="general-medicine", **wish):
    return clinic.propose_appointment_change(
        patient, AppointmentWish(action=action, department_id=department_id, **wish)).proposal


class Client:
    """The API, asked by one signed-in person."""

    def __init__(self, http, username=None):
        self.http, self.token = http, auth._start_session(auth._user(username)).token if username else ""

    def by(self, username):
        return Client(self.http, username)

    def request(self, method, path, headers=None, **kwargs):
        return self.http.request(method, path, headers=headers or {"Authorization": f"Bearer {self.token}"}, **kwargs)

    def get(self, path, **kwargs): return self.request("GET", path, **kwargs)
    def post(self, path, **kwargs): return self.request("POST", path, **kwargs)
    def put(self, path, **kwargs): return self.request("PUT", path, **kwargs)
    def delete(self, path, **kwargs): return self.request("DELETE", path, **kwargs)


@pytest.fixture
def client():
    return Client(TestClient(api.app))  # not used as a context manager: skips startup and the worker


def waiting(mid="M1", **fields):
    functions.insert_message(Message(
        message_id=mid, patient_id="P001", text="x",
        **{"status": MessageStatus.HITL_PENDING, "draft_response": "secret draft", "clinical_reasoning": "secret", **fields}))


def respond(client, mid="M1", text="secret draft", doctor="D001"):
    return client.by(doctor.lower()).post(f"/doctor/respond/{mid}", json={"final_response": text})


def test_post_message(client):
    p = client.by("p001")
    r = p.post("/messages", json={"patient_id": "P002", "text": " hi "})
    assert r.status_code == 200 and r.json()["text"] == "hi" and r.json()["patient_notice"] is None
    assert r.json()["patient_id"] == "P001"  # from the login, whatever the request says
    assert p.post("/messages", json={"text": " "}).status_code == 422


def test_too_many_unfinished_messages(client):
    p = client.by("p001")
    say = lambda text: p.post("/messages", json={"text": text}).status_code
    assert [say("hello") for _ in range(6)] == [200] * 5 + [429]
    assert say("I have chest pain") == 200  # an emergency always gets through


def test_emergency_notice_is_immediate(client):
    r = client.by("p001").post("/messages", json={"text": "I have chest pain"})
    assert "112" in r.json()["patient_notice"] and functions.get_message(r.json()["message_id"]).urgent


def test_patient_never_sees_internals(client):
    waiting()
    r = client.by("p001").get("/messages")
    assert r.status_code == 200 and "secret" not in r.text


def test_doctor_approve_edit_and_conflict(client):
    waiting()
    assert respond(client, text="  ").status_code == 422
    assert respond(client, mid="NOPE").status_code == 404
    ok = respond(client)
    assert ok.status_code == 200 and ok.json()["edited"] is False
    assert ok.json()["status_history"][-1]["status"] == "HITL_RESOLVED"
    assert respond(client, text="second doctor").status_code == 409
    assert client.by("p001").get("/messages").json()[0]["final_response"] == "secret draft"


def test_editing_the_reply_removes_the_offer(client):
    proposal = make_offer()
    waiting("M1", proposal=proposal)
    waiting("M2", proposal=proposal)
    assert respond(client, "M1", "Please call us").json()["proposal"] is None
    assert respond(client, "M2").json()["proposal"] is not None


def test_confirming_an_offer(client):
    proposal = make_offer()
    waiting(proposal=proposal)
    confirm = lambda who: client.by(who).post("/messages/M1/proposal", json={"accept": True})
    assert confirm("p001").status_code == 409  # not approved yet
    respond(client)
    assert confirm("p002").status_code == 409  # not their message
    assert confirm("p001").json()["proposal"]["status"] == "CONFIRMED"


def test_choosing_an_option_and_reading_it_back(client):
    waiting(proposal=make_offer(department_id="dermatology"), status=MessageStatus.AUTO_SENT)
    options = client.by("p001").get("/messages").json()[0]["proposal"]["options"]
    assert [o["doctor_name"] for o in options if o["appointment_id"] is None] and len(options) == 2
    r = client.by("p001").post("/messages/M1/proposal", json={"accept": True, "option": 1})
    assert [f["sender"] for f in r.json()["follow_ups"]] == ["PATIENT", "CLINIC"]
    saved = client.by("p001").get("/messages").json()[0]
    assert saved["follow_ups"] == r.json()["follow_ups"] and saved["follow_ups"][0]["at"]


def test_each_doctor_answers_their_own_messages(client):
    waiting("M1", risk="LOW", assigned_doctor_id="D002", assigned_doctor_name="Dr. Meera Iyer")
    waiting("M2", risk="HIGH", assigned_doctor_id="D002", assigned_doctor_name="Dr. Meera Iyer")
    queue = lambda d: [m["message_id"] for m in client.by(d).get("/doctor/queue").json()]
    assert queue("d002") == ["M2", "M1"] and queue("d001") == ["M2"]
    refused = respond(client, "M1", doctor="D001")
    assert refused.status_code == 403 and "Dr. Meera Iyer" in refused.json()["detail"]
    urgent = respond(client, "M2", doctor="D001").json()
    assert (urgent["resolved_by"], urgent["assigned_doctor_name"]) == ("D001", "Dr. Anil Sharma")


def test_answered_messages_stay_with_the_doctor_who_answered(client):
    answered = lambda d: [m["message_id"] for m in client.by(d).get("/doctor/answered").json()]
    waiting("M1", risk="HIGH", assigned_doctor_id="D002")
    waiting("M2", proposal=make_offer())
    waiting("M3")
    waiting("AUTO", status=MessageStatus.AUTO_SENT, resolved_by="AUTO")
    assert answered("d001") == []
    respond(client, "M2"), respond(client, "M1", text="my own words")
    client.by("p001").post("/messages/M2/proposal", json={"accept": False})
    assert answered("d001") == ["M1", "M2"]  # by answer time, not by the patient's later click
    assert answered("d002") == []


def test_clinic_setup_routes(client):
    client = client.by("admin")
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


def test_leave_belongs_to_the_doctor(client):
    leave = {"start_date": "2099-01-01", "end_date": "2099-01-05", "reason": "private reason"}
    me, colleague = client.by("d001"), client.by("d002")
    assert colleague.post("/doctors/D001/time-off", json=leave).status_code == 403
    off = me.post("/doctors/D001/time-off", json=leave).json()["time_off"][0]
    path = f"/doctors/D001/time-off/{off['time_off_id']}"
    assert "private reason" in me.get("/doctors/all").text and "private reason" in client.by("admin").get("/doctors/all").text
    assert "private reason" not in colleague.get("/doctors/all").text and "private reason" not in client.by("p001").get("/doctors").text
    assert colleague.delete(path).status_code == 403 and colleague.get("/doctors/D001/appointments").status_code == 403
    assert me.delete(path).json()["time_off"] == [] and me.get("/doctors/D001/appointments").json() == []


def test_a_deactivated_doctor_is_locked_out(client):
    doctor = client.by("d001")
    client.by("admin").put("/doctors/D001/active/false")
    assert {doctor.get(p).status_code for p in ("/doctor/queue", "/doctor/answered", "/doctors/all")} == {403}


def test_preference(client):
    client = client.by("p001")
    put = lambda **p: client.put("/preference", json=p)
    assert put(doctor_id="D003").status_code == 200
    assert client.get("/preference").json() == {"doctor_id": "D003", "department_id": None}
    assert put(department_id="nope").status_code == 404 and put(doctor_id="D999").status_code == 404
    assert put().json() == {"doctor_id": None, "department_id": None}


# --- screens, talking to the real API in-process ---

@pytest.fixture
def screens(client, monkeypatch):
    def call(method, url, json=None, headers=None, timeout=None):
        r = client.request(method, url.split("8000", 1)[1], json=json, headers=headers)
        out = requests.Response()
        out.status_code, out._content = r.status_code, r.content
        return out

    monkeypatch.setattr(api.get_settings(), "backend_base_url", "http://localhost:8000")
    monkeypatch.setattr(requests, "request", call)


def screen(username, page=None):
    """The page of this person, already signed in."""
    session = auth._start_session(auth._user(username))
    page = page or ("patient" if session.user.role == "PATIENT" else "doctor")
    at = AppTest.from_file(f"streamlit_{page}.py", default_timeout=30)
    for key, value in {"token": session.token, "user": session.user.model_dump(mode="json"),
                       "clinic_name": session.clinic_name}.items():
        at.session_state[key] = value
    return at.run()


def button(at, label):
    return next(b for b in at.button if label in b.label)


def test_doctor_screen_survives_a_crashed_message(screens):
    """Regression: a message without a risk score broke the whole queue."""
    waiting("M1", draft_response=None, hitl_reason="Automated processing failed")
    waiting("M2", risk="LOW", risk_confidence=0.5)
    at = screen("d001")
    assert not at.exception
    assert button(at, "Send answer").disabled      # nothing to send yet
    button(at, "Skip").click().run()
    button(at, "Approve").click().run()
    assert not at.exception and at.success[0].value == "Sent."
    assert functions.get_message("M2").status == MessageStatus.HITL_RESOLVED
    # It moved from the left section to the right one, with the sent answer.
    assert [s.value for s in at.subheader][:2] == ["📥 In queue", "✅ Answered"]
    assert "P001" in next(e.label for e in at.expander if e.label.startswith("✅"))
    assert "secret draft" in shown(at)


def test_doctor_screen_handles_already_resolved(screens, monkeypatch):
    waiting()
    at = screen("d001")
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
    at = screen("p001")
    assert not at.exception
    return at


def shown(at):
    """Without the list under the bell."""
    bell = [id(t) for menu in at.get("popover") for t in menu.get("text")]
    return [t.value for t in at.text if id(t) not in bell]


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
    assert shown(at) == ["book", "No, thanks", "No changes were made."]  # latest at the bottom
    assert db["appointments"].count_documents({}) == 0


def test_patient_screen_saves_a_preference(screens):
    at = screen("p001")
    at.selectbox[0].set_value(("D003", None)).run()
    button(at, "Save preference").click().run()
    assert not at.exception and functions.get_patient("P001").preferred_doctor_id == "D003"


def test_patient_screen_shows_the_question_with_its_choices(screens):
    ask = lambda mid: functions.insert_message(Message(
        message_id=mid, patient_id="P001", text="appointment please", status=MessageStatus.AUTO_SENT,
        final_response="Which one?", appointment_request={"action": "BOOK", "choices": ["Dermatology"]}))
    ask("M1"), ask("M2")
    at = screen("p001")
    assert [b.label for b in at.button].count("Dermatology") == 1  # only for the latest question
    button(at, "Dermatology").click().run()
    assert not at.exception and shown(at)[-1] == "Dermatology"     # sent word for word
    # Regression: this emptied the upload box late, and the next file picked was lost.
    assert "sent" not in at.session_state
    assert "Dermatology" not in [b.label for b in at.button]


def test_doctor_edit_removes_the_choices(client):
    fields = dict(appointment_request={"action": "BOOK", "choices": ["Dermatology"]})
    waiting("M1", **fields)
    waiting("M2", **fields)
    choices = lambda: {m["message_id"]: m["choices"] for m in client.by("p001").get("/messages").json()}
    assert choices() == {"M1": [], "M2": []}  # not approved yet
    respond(client, "M1"), respond(client, "M2", "Please call us")
    assert choices() == {"M1": ["Dermatology"], "M2": []}


def test_doctor_screen_leave(screens):
    at = screen("d005")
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
    at = screen("d005")
    button(at, "Remove").click().run()
    assert not at.exception and clinic.get_doctor("D005").time_off == []


def in_popup(opener, **values):
    """Open a pop-up on a fresh page, fill it in and press Save."""
    at = screen("admin")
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
    assert any("already works here" in e.value for e in at.error)       # the pop-up explains, and stays open
    in_popup("edit_D009", **{"Short profile": "Eye specialist"})
    assert clinic.get_doctor("D009").profile == "Eye specialist" and clinic.get_doctor("D009").name == "Dr. Asha Menon"


def test_doctor_screen_adds_a_department(screens):
    at = in_popup("add_Departments", Name="Eye Care", **{"Words patients use, separated by commas": "eye, vision"})
    assert at.success[0].value == "Department added."
    assert next(d for d in clinic.list_departments() if d.name == "Eye Care").keywords == ["eye", "vision"]
    assert any("Eye Care" in m.value and "no doctors yet" in m.value for m in at.markdown)


def test_doctor_screen_deactivates_the_selected_doctor(screens):
    at = screen("admin")
    at.button(key="active_D001").click().run()
    assert not at.exception and clinic.get_doctor("D001").active is False
    assert not next(s for s in at.selectbox if s.label == "Doctor").options[0].startswith("Dr. Anil")


# --- Milestone 4 ---

def test_reject_escalate_and_assign_routes(client):
    waiting(risk="LOW", intent="GENERAL_QUERY", assigned_doctor_id="D001")
    post = lambda what, **body: client.by("d001").post(f"/doctor/{what}/M1", json=body)
    assert post("reject", reason=" ").status_code == 422 and post("escalate").status_code == 422
    assert post("reject", reason="Wrong information").json()["draft_response"] is None
    assert post("assign", to_doctor_id="D001").status_code == 409
    assert "112" in post("escalate", reason="private remark").json()["patient_notice"]
    assert post("assign", to_doctor_id="D002", note="private remark").json()["assigned_doctor_id"] == "D002"
    assert client.by("d005").get("/doctor/queue").json() == []  # another department
    item, = client.by("d001").get("/doctor/queue").json()
    assert (item["priority"], item["overdue"], len(item["review_history"])) == ("URGENT", False, 3)
    seen = client.by("p001").get("/messages")
    assert "private remark" not in seen.text and "Wrong information" not in seen.text and "secret" not in seen.text
    assert seen.json()[0]["assigned_doctor_name"] == "Dr. Meera Iyer" and "112" in seen.json()[0]["patient_notice"]


def test_review_rules_routes(client):
    client = client.by("admin")
    rules = client.get("/review-rules").json()
    assert client.put("/review-rules", json=rules | {"review_intents": ["SCHEDULING"]}).status_code == 200
    assert client.get("/review-rules").json()["review_intents"] == ["SCHEDULING"]
    assert client.put("/review-rules", json=rules | {"review_intents": ["SYMPTOM_ESCALATION"]}).status_code == 422


def ago(minutes):
    return utcnow() - timedelta(minutes=minutes)


def test_patient_screen_reads_from_top_to_bottom(screens):
    """The user's example: an appointment, then Dermatology, then No, thanks."""
    def said(mid, text, reply, minutes, **fields):
        functions.insert_message(Message(
            message_id=mid, patient_id="P001", text=text, final_response=reply, created_at=ago(minutes),
            status=MessageStatus.AUTO_SENT, status_history=[{"status": "AUTO_SENT", "at": ago(minutes - 0.5)}], **fields))

    said("M2", "Dermatology", "These times are open", 20, follow_ups=[
        {"sender": "PATIENT", "text": "No, thanks", "at": ago(10)}, {"sender": "CLINIC", "text": "No changes were made.", "at": ago(10)}])
    said("M1", "I want an appointment", "Which department?", 30)
    at = screen("p001")
    assert not at.exception
    # The latest message is the last one. The patient's own are "user" bubbles, shown on the right.
    assert [(b.name, [e.value for e in [*b.text, *b.markdown]]) for b in at.chat_message] == [
        ("user", ["I want an appointment"]), ("assistant", ["Which department?"]),
        ("user", ["Dermatology"]), ("assistant", ["These times are open"]),
        ("user", ["No, thanks"]), ("assistant", ["No changes were made."])]
    assert "In reply to:" not in [c.value for c in at.caption]


def test_patient_screen_a_late_answer_comes_last_with_its_question(screens):
    functions.insert_message(Message(
        message_id="M1", patient_id="P001", text="Can you renew my Lipitor?", final_response="Renewed", created_at=ago(60),
        assigned_doctor_name="Dr. X",
        status=MessageStatus.HITL_RESOLVED, status_history=[{"status": "HITL_RESOLVED", "at": ago(1)}]))
    functions.insert_message(Message(message_id="M2", patient_id="P001", text="hello?", created_at=ago(30),
                                     patient_notice="Call 112"))
    at = screen("p001")
    assert not at.exception and shown(at) == ["Can you renew my Lipitor?", "hello?", "“Can you renew my Lipitor?”"]
    captions = [c.value for c in at.chat_message[-1].caption]
    assert captions[:2] == ["**Dr. X**", "In reply to:"]
    assert "Processing" in at.chat_message[1].caption[0].value
    assert [e.value for e in at.error] == ["Call 112"]  # in sight while nobody has answered


def test_patient_screen_sends_from_the_message_box(screens, monkeypatch):
    at = screen("p001")
    at.chat_input[0].set_value("  hello  ").run()
    assert not at.exception and shown(at) == ["hello"]
    monkeypatch.setattr(requests, "request", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError()))
    at.chat_input[0].set_value("a long text").run()
    assert not at.exception and any("Not sent" in e.value for e in at.error)
    assert "a long text" in shown(at)  # not lost


# --- files ---

PDF, PNG = b"%PDF-1.7 blood", base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


def send_files(client, *files, text=""):
    return client.by("p001").post("/messages", json={"text": text, "files": [
        {"name": n, "data": base64.b64encode(d).decode()} for n, d in files]})


def test_files_in_a_message(client):
    r = send_files(client, ("blood.pdf", PDF), ("rash.png", PNG), text="please look")
    assert r.status_code == 200
    sent = r.json()["attachments"]
    assert [a["name"] for a in sent] == ["blood.pdf", "rash.png"] and "data" not in sent[0]
    p = client.by("p001")
    assert len(p.get("/files").json()) == 2
    got = p.get(f"/files/{sent[0]['file_id']}")
    assert got.content == PDF and got.headers["content-type"] == "application/pdf"
    assert got.headers["content-disposition"] == "attachment" and got.headers["x-content-type-options"] == "nosniff"
    assert client.by("p002").get("/files").json() == []


def test_who_can_open_a_file(client):
    sent = send_files(client, ("rash.png", PNG)).json()
    can = lambda who: client.by(who).get(f"/files/{sent['attachments'][0]['file_id']}").status_code == 200
    functions.update_message(sent["message_id"], {"risk": "MEDIUM", "assigned_doctor_id": "D001"},
                             new_status=MessageStatus.HITL_PENDING)
    assert [who for who in ("p001", "p002", "d001", "d002", "admin") if can(who)] == ["p001", "d001"]
    client.by("d001").post(f"/doctor/assign/{sent['message_id']}", json={"to_doctor_id": "D002"})
    assert can("d002") and can("d001") and not can("d003")  # who worked on it can still look
    assert client.by("d001").get("/files/F0").status_code == 404


def test_a_refused_file_sends_nothing(client):
    r = send_files(client, ("a.pdf", PDF), ("virus.pdf", b"MZ"), text="look")
    assert r.status_code == 422 and "virus.pdf can't be used" in r.json()["detail"]
    assert client.by("p001").get("/messages").json() == [] and client.by("p001").get("/files").json() == []
    assert send_files(client).status_code == 422                       # neither text nor file
    assert send_files(client, ("a.pdf", PDF)).json()["text"] == ""     # a file alone is fine


def downloads(at):
    return [d.proto.label for d in at.get("download_button")]


def test_patient_screen_shows_files_in_the_chat_and_under_documents(screens, client):
    send_files(client, ("blood_test.pdf", PDF), ("rash.png", PNG))
    at = screen("p001")
    assert not at.exception and [t.label for t in at.tabs] == ["👤 My details", "📎 My documents"]
    assert sorted(downloads(at)) == ["📎 blood_test.pdf"] * 2 + ["📎 rash.png"] * 2


@pytest.mark.parametrize("picture", [PNG, PNG[:30]])  # the second one is damaged
def test_doctor_screen_shows_files_in_the_queue_and_when_answered(screens, client, picture):
    mid = send_files(client, ("rash.png", picture), ("blood.pdf", PDF)).json()["message_id"]
    functions.update_message(mid, {"risk": "MEDIUM", "assigned_doctor_id": "D001"}, new_status=MessageStatus.HITL_PENDING)
    at = screen("d001")
    assert not at.exception and "(no text, only a file)" in shown(at)
    assert downloads(at) == ["📎 rash.png", "📎 blood.pdf"]
    at.text_area[0].set_value("Looks fine").run()
    button(at, "Send answer").click().run()
    assert not at.exception
    at = screen("d001")
    assert not at.exception and downloads(at) == ["📎 rash.png", "📎 blood.pdf"]


def queue_action(label, submit, fill=lambda at: None):
    """Open one of the pop-ups for the waiting message, fill it in and submit it."""
    at = screen("d001")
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
    at = screen("d001")
    assert at.text_area[0].value == "" and button(at, "Send answer").disabled and button(at, "Reject").disabled
    assert any("rejected the draft: Wrong information" in t for t in shown(at))
    at.text_area[0].set_value("My own answer").run()
    button(at, "Send answer").click().run()
    assert functions.get_message("M1").final_response == "My own answer"


def test_doctor_screen_escalates(screens):
    waiting(risk="LOW", intent="GENERAL_QUERY", assigned_doctor_id="D001")
    at = queue_action("Escalate", "Make it urgent")
    assert "say why" in at.error[0].value and not functions.get_message("M1").escalated
    fill = lambda at: next(t for t in at.text_input if t.label == "Why is it urgent?").set_value("sounds serious")
    queue_action("Escalate", "Make it urgent", fill)
    assert functions.get_message("M1").escalated
    at = screen("d001")
    assert any("🔴 Urgent" in m.value for m in at.markdown) and button(at, "Escalate").disabled
    assert any("escalated this to General Medicine: sounds serious" in t for t in shown(at))
    at = screen("d002")
    assert any("escalated to your department" in i.value for i in at.info)
    at = screen("d003")
    assert any("No messages waiting" in i.value for i in at.info)


def test_doctor_screen_hands_over_and_takes_over(screens):
    waiting(risk="LOW", intent="GENERAL_QUERY", assigned_doctor_id="D001")
    pick = lambda at: next(s for s in at.selectbox if s.label == "Doctor").set_value("D003")
    at = queue_action("Hand over", "Hand over", pick)
    waiting("M2", risk="HIGH", assigned_doctor_id="D002")
    at = screen("d001")
    button(at, "Take over").click().run()
    assert not at.exception and functions.get_message("M2").assigned_doctor_id == "D001"


def test_doctor_screen_review_rules(screens):
    at = screen("admin")
    at.multiselect[0].set_value(["SCHEDULING"])
    at.number_input[0].set_value(5)
    at.number_input[1].set_value(2.5)
    next(b for b in at.button if b.label == "Update rules").click().run()
    rules = clinic.get_review_rules()
    assert not at.exception and at.success[0].value == "Review rules saved."
    assert (rules.review_intents, rules.urgent_minutes, rules.soon_minutes) == (["SCHEDULING"], 5, 150)
