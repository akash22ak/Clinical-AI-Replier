"""Logins, roles, separate clinics, the queue for the AI, and the external health record."""
import json
import threading
from datetime import timedelta

import httpx
import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import api, auth, clinic, ehr, functions, llm, seed, worker
from app.data import AccountIn, Clinic, HealthRecord, Message, MessageStatus, PasswordIn, Role, utcnow
from app.rag import retriever
from tests.test_api import Client, button, client, screen, screens, waiting  # noqa: F401  (fixtures too)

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
    assert [a.ok for a in auth.list_activity() if a.username == "p001"] == [True] + [False] * 5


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
EVERYONE = {"GET /files/{file_id}", "GET /departments", "GET /doctors", "POST /auth/password", "POST /auth/logout"}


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
    button(at, "Sign out").click().run()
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
    button(at, "Change password").click().run()
    assert not at.exception and at.tabs and "Password changed" in at.success[0].value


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
