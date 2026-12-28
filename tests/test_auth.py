"""Logins, roles, separate clinics, the queue for the AI, and the external health record."""
import json
import threading
from datetime import timedelta

import httpx
import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import api, auth, clinic, ehr, functions, llm, notifications, seed, ui, worker
from app.data import AppointmentAction, Clinic, HealthRecord, Message, MessageStatus, PasswordIn, utcnow
from app.rag import retriever
from tests.test_api import button, client, make_offer, respond, screen, screens, waiting  # noqa: F401  (fixtures too)

PASSWORD = "demo-password"


def sign_in(client, username, password=PASSWORD):
    return client.post("/auth/login", json={"username": username, "password": password})


def other_clinic(clinic_id="north"):
    functions.save_clinic(Clinic(clinic_id=clinic_id, name="North Clinic"))
    with functions.use_clinic(clinic_id):
        seed.seed()


# --- logins ------------------------------------------------------------------

def test_sign_in_and_out(client, db):
    session = sign_in(client, " P001 ").json()
    assert (session["user"]["person_id"], session["user"]["role"]) == ("P001", "PATIENT")
    me = {"Authorization": f"Bearer {session['token']}"}
    assert client.get("/messages", headers=me).status_code == 200
    # Neither the token nor the password can be read from the database.
    stored = json.dumps([*db["sessions"].find({}, {"_id": 0}), *db["users"].find({}, {"_id": 0})], default=str)
    assert session["token"] not in stored and PASSWORD not in stored and "password_hash" not in json.dumps(session)
    client.post("/auth/logout", headers=me)
    assert client.get("/messages", headers=me).status_code == 401


def test_a_session_ends_after_its_time(client, db):
    p = client.by("p001")
    db["sessions"].update_many({}, {"$set": {"expires_at": utcnow() - timedelta(seconds=1)}})
    assert p.get("/messages").status_code == 401


def test_wrong_passwords_lock_the_login_for_a_while(client, db):
    tries = [sign_in(client, "p001", "wrong") for _ in range(5)]
    unknown = sign_in(client, "nobody", "wrong")
    assert {r.status_code for r in tries} == {401} and unknown.json() == tries[0].json()  # doesn't say which was wrong
    assert sign_in(client, "p001").status_code == 429 and sign_in(client, "p002").status_code == 200
    db["login_attempts"].update_many({}, {"$set": {"until": utcnow() - timedelta(seconds=1)}})
    assert sign_in(client, "p001").status_code == 200
    log = [a for a in auth.list_activity() if a.username == "p001"]
    assert [a.ok for a in log if a.action == "signed in"] == [True] + [False] * 5
    assert [a.action for a in log].count("was locked out") == 1


def test_changing_the_password(client):
    p, phone = client.by("p001"), client.by("p001")
    change = lambda old, new: p.post("/auth/password", json={"old_password": old, "new_password": new}).status_code
    assert [change("wrong", "a-new-password"), change(PASSWORD, "short"), change(PASSWORD, "my-P001-word"),
            change(PASSWORD, PASSWORD)] == [409] * 4
    assert change(PASSWORD, "a-new-password") == 200
    assert p.get("/messages").status_code == 200 and phone.get("/messages").status_code == 401
    assert sign_in(client, "p001").status_code == 401 and sign_in(client, "p001", "a-new-password").status_code == 200


def test_registration_always_makes_a_new_patient(client, settings, monkeypatch):
    form = {"clinic_id": "main", "name": "John Doe", "dob": "1995-04-10", "username": "john", "password": "long-enough"}
    register = lambda **change: client.post("/auth/register", json=form | change)
    made = register().json()
    assert made["user"]["person_id"] == "P004"  # not P001, who has the same name and birthday
    before = len(functions.list_patients())
    assert register().status_code == 409 and register(username="jane", password="short").status_code == 409
    assert register(username="jane", dob="2999-01-01").status_code == 422
    assert register(username="jane", clinic_id="nope").status_code == 404 and register(username="a b").status_code == 422
    assert len(functions.list_patients()) == before
    monkeypatch.setattr(settings, "allow_registration", False)
    assert register(username="jane").status_code == 409 and client.get("/auth/clinics").json() == []


def test_admin_manages_logins(client):
    admin = client.by("admin")
    asha = admin.post("/doctors", json={"name": "Asha Menon", "department_id": "dermatology", "profile": ""}).json()
    assert [p["person_id"] for p in admin.get("/accounts").json()["without_login"]] == [asha["doctor_id"]]
    form = {"role": "DOCTOR", "username": "asha", "person_id": asha["doctor_id"]}
    made = admin.post("/accounts", json=form).json()
    assert admin.post("/accounts", json=form | {"username": "asha2"}).status_code == 409  # one login each
    assert admin.post("/accounts", json=form | {"person_id": "D999"}).status_code == 404
    assert admin.post("/accounts", json={"role": "ADMIN", "username": "boss"}).status_code == 409  # no name
    session = sign_in(client, "asha", made["password"]).json()
    me = {"Authorization": f"Bearer {session['token']}"}
    assert client.get("/doctor/queue", headers=me).status_code == 403  # must choose a password first
    client.post("/auth/password", headers=me, json={"old_password": made["password"], "new_password": "my-own-words"})
    assert client.get("/doctor/queue", headers=me).status_code == 200
    again = admin.post("/accounts/asha/reset").json()["password"]
    assert client.get("/doctor/queue", headers=me).status_code == 401 and sign_in(client, "asha", again).status_code == 200
    assert admin.put("/accounts/asha/active/false").json()["active"] is False
    assert sign_in(client, "asha", again).status_code == 401
    # Not yourself: you would be locked out before reading the new password.
    assert admin.put("/accounts/admin/active/false").status_code == admin.post("/accounts/admin/reset").status_code == 409
    assert "password_hash" not in admin.get("/accounts").text


def test_seeding_again_keeps_changed_passwords(client, capsys):
    auth.change_password(auth._user("p001"), PasswordIn(old_password=PASSWORD, new_password="my-own-words"), "")
    seed.seed()
    assert "exist already" in capsys.readouterr().out
    seed.seed(new_password=True)
    assert "p001" not in capsys.readouterr().out and sign_in(client, "p001", "my-own-words").status_code == 200


# --- who may do what ---------------------------------------------------------

PUBLIC = {"/health", "/auth/login", "/auth/register", "/auth/clinics"}
ROUTES = [(m, r.path) for r in api.app.routes if hasattr(r, "dependant") for m in r.methods]
FILL = {"message_id": "M1", "file_id": "F1", "doctor_id": "D001", "time_off_id": "L1", "patient_id": "P001",
        "username": "p001", "active": "true"}
PATIENT = {"POST /messages", "GET /messages", "POST /messages/{message_id}/proposal", "GET /files", "GET /preference",
           "PUT /preference"}
DOCTOR = {"GET /doctor/queue", "GET /doctor/answered", "GET /doctor/health-record/{message_id}",
          "POST /doctor/respond/{message_id}", "POST /doctor/reject/{message_id}", "POST /doctor/escalate/{message_id}",
          "POST /doctor/assign/{message_id}"}
STAFF = {"GET /doctors/all", "POST /doctors/{doctor_id}/time-off", "GET /doctors/{doctor_id}/appointments",
         "DELETE /doctors/{doctor_id}/time-off/{time_off_id}"}
EVERYONE = {"GET /files/{file_id}", "GET /departments", "GET /doctors", "POST /auth/password", "POST /auth/logout",
            "GET /auth/me", "GET /notifications", "POST /notifications/seen",
            "POST /notifications/clear", "GET /auth/profile", "PUT /auth/profile"}


@pytest.mark.parametrize("method,path", [r for r in ROUTES if r[1] not in PUBLIC])
def test_every_route_checks_the_login_and_the_role(client, method, path):
    """A new route without a check, or one missing in the lists above, fails here."""
    url, name = path.format(**FILL), f"{method} {path}"
    assert client.request(method, url).status_code == 401
    assert client.request(method, url, headers={"Authorization": "Bearer guess"}).status_code == 401
    # Without a body, an allowed request stops later: at the missing data or the unknown message.
    refused = {role for who, role in (("p001", "PATIENT"), ("d001", "DOCTOR"), ("admin", "ADMIN"))
               if client.by(who).request(method, url).json() == {"detail": "Your login can't do this."}}
    allowed = ({"PATIENT", "DOCTOR", "ADMIN"} if name in EVERYONE else {"PATIENT"} if name in PATIENT else
               {"DOCTOR"} if name in DOCTOR else {"DOCTOR", "ADMIN"} if name in STAFF else {"ADMIN"})
    assert refused == {"PATIENT", "DOCTOR", "ADMIN"} - allowed


# --- clinics -----------------------------------------------------------------

def test_clinics_never_see_each_other(client):
    other_clinic()
    here, there = client.by("p001"), client.by("north-p001")  # both are patient P001
    here.post("/messages", json={"text": "secret of main"})
    mid = there.post("/messages", json={"text": "secret of north"}).json()["message_id"]
    assert [m["text"] for m in here.get("/messages").json()] == ["secret of main"]
    assert [m["text"] for m in there.get("/messages").json()] == ["secret of north"]
    with functions.use_clinic("north"):
        functions.update_message(mid, {"risk": "HIGH"}, new_status=MessageStatus.HITL_PENDING)
    assert [m["message_id"] for m in client.by("north-d001").get("/doctor/queue").json()] == [mid]
    assert client.by("d001").get("/doctor/queue").json() == []
    assert client.by("d001").post(f"/doctor/respond/{mid}", json={"final_response": "x"}).status_code == 404
    admin = client.by("admin")
    assert not any(a["username"].startswith("north") for a in admin.get("/accounts").json()["accounts"])
    assert admin.post("/accounts/north-p001/reset").status_code == 404
    assert not any(a["username"].startswith("north") for a in admin.get("/activity").json())


def test_each_clinic_can_have_its_own_information(tmp_path, monkeypatch):
    (tmp_path / "north").mkdir()
    (tmp_path / "info.md").write_text("# Parking\nBehind the building", encoding="utf-8")
    (tmp_path / "north" / "info.md").write_text("# Parking\nNo parking", encoding="utf-8")
    monkeypatch.setattr(retriever, "DOCUMENTS_DIR", tmp_path)
    texts = lambda: [d.page_content for d in retriever.load_chunks()]
    assert texts() == ["Parking\nBehind the building"]
    with functions.use_clinic("north"):
        assert texts() == ["Parking\nNo parking"] and retriever._source()[0] == "clinic_info_north"
    with functions.use_clinic("south"):
        assert texts() == ["Parking\nBehind the building"] and retriever._source()[0] == "clinic_info"


def test_the_ai_works_inside_the_clinic_of_the_message(monkeypatch):
    """The graph runs some steps in other threads. They must not fall back to the main clinic."""
    other_clinic()
    seen = set()
    for name in ("node_fetch_context", "node_deidentify"):
        monkeypatch.setattr(llm, name, lambda state, name=name: seen.add(
            (functions.current_clinic(), name)) or {})
    def stop(state):
        seen.add((functions.current_clinic(), "classify"))
        raise RuntimeError("far enough")
    monkeypatch.setattr(llm, "node_classify", stop)
    graph = llm.build_graph()
    monkeypatch.setattr(llm, "get_graph", lambda: graph)
    with functions.use_clinic("north"):
        functions.insert_message(Message(message_id="M1", patient_id="P001", text="x"))
    assert worker.Worker(1).work_once()
    assert {c for c, _ in seen} == {"north"} and len(seen) == 3
    with functions.use_clinic("north"):
        assert functions.get_message("M1").status == MessageStatus.HITL_PENDING


# --- the queue for the AI ----------------------------------------------------

@pytest.fixture
def handled(monkeypatch):
    done = []
    def run(mid, patient_id, attempt):
        done.append((functions.current_clinic(), mid))
        functions.update_message(mid, {"timings": {"validate": 2.0}}, new_status=MessageStatus.AUTO_SENT)
    monkeypatch.setattr(worker, "run_workflow", run)
    return done


def pending(mid, minutes=0, **fields):
    functions.insert_message(Message(
        message_id=mid, patient_id="P001", text="x", created_at=utcnow() - timedelta(minutes=minutes), **fields))


def test_emergencies_first_then_the_oldest(handled):
    pending("NEW", 1), pending("OLD", 9), pending("URGENT", 0, urgent=True)
    w = worker.Worker(1)
    while w.work_once():
        pass
    assert [m for _, m in handled] == ["URGENT", "OLD", "NEW"]


def test_a_busy_clinic_does_not_hold_up_the_others(handled):
    other_clinic()
    for i in range(3):
        pending(f"A{i}", 10)
    with functions.use_clinic("north"):
        pending("B")
    w = worker.Worker(1)
    w.work_once(1), w.work_once(2)
    assert {c for c, _ in handled} == {"main", "north"}


def test_two_workers_never_take_the_same_message():
    pending("M1")
    assert functions.claim_next_message().message_id == "M1" and functions.claim_next_message() is None
    functions.set_lease("M1", held=False)  # an orderly stop gives it back
    assert functions.claim_next_message().attempts == 2


def test_a_dead_worker_loses_its_message(db, handled):
    pending("M1")
    functions.claim_next_message()
    db["messages"].update_one({}, {"$set": {"lease_until": utcnow() - timedelta(seconds=1)}})
    assert worker.Worker(1).work_once() and handled == [("main", "M1")]


def test_a_message_that_stops_the_server_goes_to_a_doctor(handled):
    pending("M1", attempts=worker.MAX_ATTEMPTS)
    worker.Worker(1).work_once()
    m = functions.get_message("M1")
    assert handled == [] and m.status == MessageStatus.HITL_PENDING and "stopped 3 times" in m.hitl_reason


def test_starting_and_stopping_a_real_worker(monkeypatch):
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(worker, "run_workflow", lambda *a: (started.set(), release.wait(10)))
    pending("M1")
    w = worker.Worker(2)
    w.start()
    try:
        assert started.wait(10)
        w.beat()
        assert [(x.threads, x.busy) for x in worker.live_workers()] == [(2, 1)]
        assert functions.claim_next_message() is None
        w.stop()
        assert functions.claim_next_message().message_id == "M1" and worker.live_workers() == []
    finally:
        w._stop.set(), release.set()


def test_system_numbers(client, handled):
    pending("M1", 3), pending("M2", 2)
    worker.Worker(1).work_once()
    waiting("M3", created_at=utcnow() - timedelta(days=9))
    s = client.by("admin").get("/system").json()
    assert (s["waiting_for_ai"], s["with_doctors"], s["overdue"], s["processed_today"]) == (1, 1, 1, 1)
    assert s["step_seconds"] == {"validate": 2.0} and s["longest_wait_seconds"] >= 120


# --- activity log ------------------------------------------------------------

def test_the_log_says_who_did_what_but_not_what_was_said(client):
    client.by("p001").post("/messages", json={"text": "very private words"})
    waiting("M1", assigned_doctor_id="D002", risk="LOW")
    client.by("d001").post("/doctor/respond/M1", json={"final_response": "private answer"})
    client.by("d002").post("/doctor/respond/M1", json={"final_response": "private answer"})
    r = client.by("admin").get("/activity")
    found = {(a["username"], a["action"], a["target"], a["ok"]) for a in r.json()}
    assert {("d001", "answered a message", "M1", False), ("d002", "answered a message", "M1", True)} <= found
    assert any(a[:2] == ("p001", "sent a message") and a[2].startswith("M") for a in found)
    assert "private" not in r.text


def test_every_named_action_is_a_real_route():
    assert set(api.ACTIVITY) <= {r.name for r in api.app.routes}


# --- external health record --------------------------------------------------

@pytest.fixture
def ehr_server(monkeypatch, settings):
    server = TestClient(ehr.demo_server(), base_url="http://ehr")
    monkeypatch.setattr(settings, "ehr_base_url", "http://ehr/")
    monkeypatch.setattr(ehr.httpx, "get", lambda url, params, headers, timeout: server.get(url, params=params, headers=headers))


def test_only_the_right_person_can_be_linked(client, ehr_server):
    link = lambda patient, record: client.by("admin").put(f"/patients/{patient}/health-record", json={"ehr_id": record})
    assert link("P002", "demo-1").status_code == 409 and link("P001", "demo-9").status_code == 404
    assert link("P001", "../Patient/demo-1").status_code == 409 and link("P001", "demo-1").json()["ehr_id"] == "demo-1"
    assert link("P001", "").json()["ehr_id"] is None


def test_doctors_see_the_record_of_their_patients_only(client, ehr_server):
    waiting("M1", assigned_doctor_id="D001", risk="LOW")
    read = lambda who: client.by(who).get("/doctor/health-record/M1")
    assert read("d001").status_code == 404  # not linked yet
    ehr.link_patient("P001", "demo-1")
    r = HealthRecord(**read("d001").json())
    assert (r.allergies, r.conditions, r.medications) == (["Penicillin"], ["Hypertension"], ["Lisinopril 10 mg daily"])
    assert not r.incomplete and read("d003").status_code == 404


def test_a_partial_record_says_so_and_doubtful_entries_are_shown(monkeypatch):
    answers = {
        "Patient/x": {"name": [{"text": "A B"}], "birthDate": "2000-01-01"},
        "Condition": {"entry": [{"resource": {"resourceType": "Condition", "code": {"text": t}, "clinicalStatus": {
            "coding": [{"code": s}]}}} for t, s in (("old", "resolved"), ("now", "active"))]},
        "MedicationRequest": {"link": [{"relation": "next"}]},
        "AllergyIntolerance": {"entry": [{"resource": {"resourceType": "AllergyIntolerance", "code": {"coding": [{"display": "Latex"}]}}}]},
    }
    monkeypatch.setattr(ehr, "_get", lambda path, **params: answers[path])
    r = ehr.read_record("x")
    assert (r.conditions, r.allergies, r.incomplete) == (["now"], ["Latex"], True)


def test_ehr_problems_are_explained(client, settings, monkeypatch):
    waiting("M1", assigned_doctor_id="D001")
    functions._col("patients").update_one({"patient_id": "P001"}, {"$set": {"ehr_id": "x"}})
    read = lambda: client.by("d001").get("/doctor/health-record/M1")
    assert read().status_code == 409  # not set up
    monkeypatch.setattr(settings, "ehr_base_url", "http://ehr")
    monkeypatch.setattr(ehr.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("down")))
    assert read().status_code == 502 and "can't be reached" in read().json()["detail"]


# --- screens -----------------------------------------------------------------

def fill(at, **values):
    for label, value in values.items():
        next(t for t in at.text_input if t.label == label.replace("_", " ")).set_value(value)


def test_signing_in_and_out_on_the_page(screens):
    waiting(final_response="hello", status=MessageStatus.AUTO_SENT)
    at = AppTest.from_file("streamlit_patient.py", default_timeout=30).run()
    assert not at.exception and not at.chat_input
    fill(at, Username="p001", Password="wrong")
    button(at, "Sign in").click().run()
    assert "Wrong username" in at.error[0].value
    fill(at, Username="p001", Password=PASSWORD)
    button(at, "Sign in").click().run()
    assert not at.exception and at.chat_input and any("Patient ID P001" in m.value for m in at.markdown)
    button(at, "Log out").click().run()
    assert not at.exception and not at.chat_input and "token" not in at.session_state


def test_each_page_is_for_its_own_people(screens):
    for page, username in (("patient", "d001"), ("doctor", "p001")):
        at = AppTest.from_file(f"streamlit_{page}.py", default_timeout=30).run()
        fill(at, Username=username, Password=PASSWORD)
        button(at, "Sign in").click().run()
        assert "page" in at.error[0].value and "token" not in at.session_state


@pytest.mark.parametrize("username", ["p001", "d001", "admin"])
def test_an_ended_session_leads_back_to_the_login(screens, db, username):
    at = screen(username)
    db["sessions"].delete_many({})
    at.run()
    assert not at.exception and button(at, "Sign in") and not at.chat_input


def test_staff_tabs_by_role(screens):
    assert [t.label for t in screen("d001").tabs] == ["Messages", "Appointments", "Leave"]
    at = screen("admin")
    assert not at.exception and [t.label for t in at.tabs] == [
        "Doctors", "Departments", "Leave", "Patients", "Logins", "Review rules", "Activity", "System"]


def test_a_new_login_must_choose_a_password(screens):
    made = auth.reset_password(auth._user("admin"), "d001")
    at = AppTest.from_file("streamlit_doctor.py", default_timeout=30).run()
    fill(at, Username="d001", Password=made.password)
    button(at, "Sign in").click().run()
    assert not at.tabs and "own password" in at.info[0].value
    fill(at, Current_password=made.password, New_password="my-own-words", New_password_again="my-own-words")
    button(at, "Save password").click().run()
    assert not at.exception and at.tabs and "Password changed" in at.toast[0].value


def test_admin_screen_shows_a_new_password_once(screens):
    at = screen("admin")
    at.button(key="reset_p001").click().run()
    assert not at.exception and "`p001`" in at.success[0].value
    password = at.success[0].value.split("password `")[1].split("`")[0]
    assert auth.login("p001", password)
    at.run()
    assert not at.success


def test_doctor_screen_shows_the_health_record(screens, ehr_server):
    waiting(assigned_doctor_id="D001", risk="LOW")
    ehr.link_patient("P001", "demo-1")
    at = screen("d001")
    assert not any("Penicillin" in t.value for t in at.text)
    button(at, "Show health record").click().run()
    assert not at.exception and any("Penicillin" in t.value for t in at.text)
    at.run()
    assert [a.action for a in auth.list_activity()].count("opened a health record") == 1


def test_admin_checks_the_connections_on_request(screens, monkeypatch):
    asked = []
    monkeypatch.setattr(api, "_check_dependencies", lambda: asked.append(1) or {"mongodb": "ok", "ollama": "unreachable"})
    at = screen("admin")
    assert not asked and any("No worker is running" in e.value for e in at.error)
    button(at, "Check all connections").click().run()
    assert not at.exception and asked and any(e.value == "ollama: unreachable" for e in at.error)


# --- the bell ----------------------------------------------------------------

def news(who, only_new=True):
    return [n.text for n in notifications.list_notifications(auth._user(who)) if n.unread or not only_new]


def test_what_a_patient_is_told(client, db):
    waiting("M1", assigned_doctor_id="D001", assigned_doctor_name="Dr. Anil Sharma", risk="LOW", proposal=make_offer())
    assert news("p001") == []  # nothing about drafts or offers the doctor hasn't approved
    respond(client)
    client.by("p001").post("/messages/M1/proposal", json={"accept": True})
    booked, answered = news("p001")
    assert booked.startswith("Booked: ") and answered == "Dr. Anil Sharma answered “x”" and news("p002") == []
    # The day before the appointment. Not if it was booked only then.
    a = db["appointments"].find_one({})
    soon = {"start": utcnow() + timedelta(hours=5), "end": utcnow() + timedelta(hours=6)}
    db["appointments"].update_one({}, {"$set": soon})
    assert not any(t.startswith("Reminder") for t in news("p001"))
    db["appointments"].update_one({}, {"$set": {"history.0.at": utcnow() - timedelta(days=3)}})
    assert any(t.startswith("Reminder: ") and "Dr. " in t for t in news("p001")) and a


def test_what_a_doctor_is_told(client, db):
    now = utcnow()
    waiting("M1", assigned_doctor_id="D001", risk="LOW", intent="GENERAL_QUERY")
    assert news("d001") == ["New message from P001"] and news("d002") == []
    client.by("d001").post("/doctor/assign/M1", json={"to_doctor_id": "D002"})
    assert news("d001") == [] and news("d002") == ["Dr. Anil Sharma handed you a message from P001"]
    client.by("d002").post("/doctor/escalate/M1", json={"reason": "private remark"})
    assert news("d001") == ["Dr. Meera Iyer escalated a message from P001"] and news("d005") == []
    assert news("d002") == ["Dr. Anil Sharma handed you a message from P001"]  # not about their own click
    db["messages"].update_one({}, {"$set": {"review_history.1.at": now - timedelta(hours=1)}})
    assert news("d002") == ["Overdue: the message from P001"]
    respond(client, doctor="D002")
    assert news("d002") == []  # done


def test_a_doctor_is_told_about_bookings(client):
    for mid, accept in (("M1", True), ("M2", False)):
        waiting(mid, risk="LOW", assigned_doctor_id="D001", proposal=make_offer(doctor_ids=["D001"], department_id=None))
        respond(client, mid)
        client.by("p001").post(f"/messages/{mid}/proposal", json={"accept": accept})
    declined, booked = news("d001")
    assert booked.startswith("P001 booked ") and declined == "P001 declined the appointment you sent" and news("d002") == []
    offer = make_offer(AppointmentAction.CANCEL, department_id=None)
    waiting("M3", proposal=offer, status=MessageStatus.AUTO_SENT)
    client.by("p001").post("/messages/M3/proposal", json={"accept": True})
    assert news("d001")[0].startswith("P001 cancelled ")


def test_what_an_admin_is_told(client, db):
    client.post("/auth/register", json={
        "clinic_id": "main", "name": "New One", "dob": "2000-01-01", "username": "newone", "password": "long-enough"})
    for _ in range(7):
        sign_in(client, "d001", "wrong")
    waiting("M1", created_at=utcnow() - timedelta(days=9), assigned_doctor_name="Dr. Anil Sharma")
    pending("M2", 20)
    found = news("admin", only_new=False)
    assert sorted(found) == sorted([
        "New patient registered: New One (P004)", "Login d001 was locked after too many wrong passwords",
        "Overdue: a message for Dr. Anil Sharma",
        "The AI is slow or not running: 1 waiting for over 15 minutes. See System."])


def test_seen_means_seen_and_later_news_stays_new(client):
    waiting("M1", status=MessageStatus.AUTO_SENT)
    p = client.by("p001")
    first, = p.get("/notifications").json()
    assert first["unread"]
    waiting("M2", status=MessageStatus.AUTO_SENT)  # arrives while the list is open
    p.post("/notifications/seen", json={"until": first["at"]})
    assert [n["unread"] for n in client.by("p001").get("/notifications").json()] == [True, False]  # on every device
    p.post("/notifications/seen", json={"until": "2999-01-01T00:00:00Z"})
    p.post("/notifications/seen", json={"until": "2000-01-01T00:00:00Z"})
    assert news("p001") == []
    assert notifications._shared("users").find_one({"username": "p001"})["notifications_seen_at"] <= utcnow()


def test_clearing_the_list(client, db):
    waiting("M1", assigned_doctor_id="D001", risk="LOW", intent="GENERAL_QUERY")
    d = client.by("d001")
    first, = d.get("/notifications").json()
    waiting("M2", assigned_doctor_id="D001", risk="LOW", intent="GENERAL_QUERY")  # arrives while the list is open
    d.post("/notifications/clear", json={"until": first["at"]})
    assert len(d.get("/notifications").json()) == 1
    d.post("/notifications/clear", json={"until": "2999-01-01T00:00:00Z"})
    assert d.get("/notifications").json() == [] and len(d.get("/doctor/queue").json()) == 2  # still to be answered
    # Overdue is news again.
    db["messages"].update_one({"message_id": "M1"}, {"$set": {"created_at": utcnow() - timedelta(days=9)}})
    db["users"].update_one({"username": "d001"}, {"$set": {"notifications_cleared_at": utcnow() - timedelta(days=8, hours=23)}})
    assert "Overdue: the message from P001" in [n["text"] for n in d.get("/notifications").json()]


def bell_label(at):
    return next(p.proto.popover.label for p in at.get("popover") if "notifications" in p.proto.popover.label)


@pytest.mark.parametrize("username", ["p001", "d001", "admin"])
def test_the_bell_on_every_page(screens, username):
    waiting("M1", risk="HIGH", created_at=utcnow() - timedelta(hours=1))
    waiting("M2", status=MessageStatus.AUTO_SENT)
    at = screen(username)
    assert not at.exception and "**1**" in bell_label(at)
    at.button(key="bell_seen").click().run()  # the script in the list presses it
    assert not at.exception and "**" not in bell_label(at)
    assert any("**New**" in c.value for c in at.caption)  # still marked while it is open
    button(at, "Clear").click().run()
    assert not at.exception and "No notifications." in [c.value for c in at.caption] and button(at, "Show all").disabled


def test_the_bell_shows_four_and_the_window_all(screens):
    for n in range(6):
        waiting(f"M{n}", status=MessageStatus.AUTO_SENT)
    at = screen("p001")
    answers = lambda: sum("The clinic answered" in t.value for t in at.text)
    assert "**6**" in bell_label(at) and answers() == 4
    button(at, "Show all").click().run()
    assert not at.exception and answers() == 4 + 6


# --- profile menu, and staying signed in -------------------------------------

@pytest.mark.parametrize("username", ["p001", "admin"])
def test_the_profile_menu_opens_the_password_window(screens, username):
    at = screen(username)
    fields = lambda: [t.label for t in at.text_input if t.label == "Current password"]
    assert fields() == []
    button(at, "Change password").click().run()
    assert not at.exception and fields()


def test_editing_the_profile(client, db):
    p, d, a = (client.by(u) for u in ("p001", "d001", "admin"))
    save = lambda who, **fields: who.put("/auth/profile", json={"name": "New Name", **fields})
    assert save(p, email="new@example.com", phone="+91 98765-43210", dob="1950-01-01").json()["name"] == "New Name"
    mine = p.get("/auth/profile").json()
    assert (mine["name"], mine["email"], mine["phone"]) == ("New Name", "new@example.com", "+91 98765-43210")
    assert mine["dob"] == "1995-04-10"  # only the clinic can change it
    assert [x["phone"] for x in a.get("/patients").json() if x["patient_id"] == "P001"] == ["+91 98765-43210"]
    save(p, email="", phone=" ")
    assert p.get("/auth/profile").json()["email"] is None

    before = d.get("/auth/profile").json()
    assert before["department_name"] == "General Medicine"
    assert save(d, about="Diabetes care", department_id="dermatology").json()["name"] == "Dr. New Name"
    doctor = next(x for x in client.by("p002").get("/doctors").json() if x["doctor_id"] == "D001")
    assert (doctor["name"], doctor["profile"], doctor["department_id"]) == ("Dr. New Name", "Diabetes care", "general-medicine")
    assert save(d, name="Kavya Rao").status_code == 409  # patients pick doctors by name

    assert save(a, name="Front Desk").json()["name"] == "Front Desk"
    assert client.by("admin").get("/auth/me").json()["user"]["name"] == "Front Desk"
    # An admin renaming a doctor changes the name on that doctor's own page too.
    a.put("/doctors/D001", json={"name": "Anil Sharma", "department_id": "general-medicine"})
    assert client.by("d001").get("/auth/me").json()["user"]["name"] == "Dr. Anil Sharma"
    assert "changed the profile" in [x.action for x in auth.list_activity()]


@pytest.mark.parametrize("fields", [
    {"name": " "}, {"name": "![x](http://evil.example/a.png)"}, {"name": "<b>Bold</b>"}, {"name": "x" * 81},
    {"email": "nobody"}, {"phone": "call me"}, {"phone": "12"}, {"about": "x" * 301}])
def test_a_wrong_profile_is_refused(client, fields):
    p = client.by("p001")
    assert p.put("/auth/profile", json={"name": "Fine Name", **fields}).status_code == 422
    assert p.get("/auth/profile").json()["name"] == "John Doe"


@pytest.mark.parametrize("username,label,shown", [
    ("p001", "Phone", "Phone"), ("d001", "About you (patients see this)", None), ("admin", "Name", None)])
def test_the_profile_window(screens, monkeypatch, username, label, shown):
    at = screen(username)
    assert any(m.value.startswith("**Hi ") for m in at.markdown)
    button(at, "Edit profile").click().run()
    fields = [f.label for f in (*at.text_input, *at.text_area)]
    assert not at.exception and label in fields and ("Phone" in fields) == bool(shown)
    # AppTest reruns the whole page instead of only the window, so the window must be asked for again.
    monkeypatch.setattr(ui, "_profile_menu", lambda user, only_leave: "Edit profile")
    fill(at.run(), Name="Sam O'Neil")
    button(at, "Save profile").click().run()
    assert not at.exception and at.toast[0].value == "Profile saved."
    assert at.session_state["user"]["name"].endswith("Sam O'Neil")


def reloaded(page, monkeypatch, **cookies):
    monkeypatch.setattr(ui, "_browser_cookies", lambda: cookies)
    return AppTest.from_file(f"streamlit_{page}.py", default_timeout=30).run()


def test_a_reload_keeps_the_login(screens, client, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, **k: requests.request("GET", url, **k))
    patient, admin = client.by("p001"), client.by("admin")
    at = reloaded("patient", monkeypatch, clinic_patient=patient.token)
    assert not at.exception and at.chat_input and at.session_state["user"]["username"] == "p001"
    at = reloaded("doctor", monkeypatch, clinic_staff=admin.token, clinic_patient=patient.token)
    assert not at.exception and at.session_state["user"]["username"] == "admin"
    # The login of one page doesn't open the other one.
    assert not reloaded("doctor", monkeypatch, clinic_staff=patient.token).tabs
    # Signed out means signed out, even though this page was loaded with the cookie.
    at = reloaded("patient", monkeypatch, clinic_patient=patient.token)
    button(at, "Log out").click().run()
    assert not at.exception and not at.chat_input and at.session_state["ended"] == patient.token
    assert not reloaded("patient", monkeypatch, clinic_patient=patient.token).chat_input
    assert not reloaded("patient", monkeypatch, clinic_patient="guess").chat_input


def test_a_reload_while_the_backend_is_away_keeps_the_cookie(screens, client, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError()))
    at = reloaded("patient", monkeypatch, clinic_patient=client.by("p001").token)
    assert not at.exception and "ended" not in at.session_state
