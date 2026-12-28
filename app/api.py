"""
FastAPI backend:
    uvicorn app.api:app --port 8000

Message routes use the async DB helpers. Everything in app/clinic.py is
synchronous, so it runs in worker threads. The AI pipeline runs in app/worker.py.

Every route needs a login, except /health and signing in. The clinic and the
patient or doctor ID always come from the login.
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from app import auth, clinic, ehr, notifications
from app.config import get_settings
from app.data import (
    Account,
    AccountIn,
    AccountList,
    Activity,
    AssignIn,
    Attachment,
    Clinic,
    Department,
    DepartmentIn,
    Doctor,
    DoctorAppointmentView,
    DoctorIn,
    DoctorPublicView,
    DoctorRespondIn,
    EhrLinkIn,
    EscalateIn,
    HealthRecord,
    LoginIn,
    Message,
    MessageIn,
    MessagePatientView,
    NewPassword,
    Notification,
    PasswordIn,
    PatientIn,
    PatientStaffView,
    PreferenceIn,
    Profile,
    ProfileIn,
    ProposalReplyIn,
    QueueItem,
    RegisterIn,
    RejectIn,
    ReviewRules,
    Role,
    SeenIn,
    Session,
    SystemStatus,
    TimeOffIn,
)
from app.functions import (
    FileError,
    add_patient,
    aget_answered_messages,
    aget_messages_for_patient,
    aget_patient,
    ainsert_message,
    count_unfinished,
    ensure_indexes,
    ensure_shared_indexes,
    enter_clinic,
    get_async_client,
    get_client,
    get_file,
    list_clinics,
    list_patient_files,
    list_patients,
    new_message_id,
    save_files,
    set_patient_preference,
    use_clinic,
)
from app.llm import emergency_notice, has_red_flag
from app.worker import Worker, live_workers, set_up_logging, system_status

logger = logging.getLogger(__name__)


MAX_UNFINISHED = 5  # messages of one patient waiting for the AI


def _prepare_databases() -> None:
    ensure_shared_indexes()
    for c in list_clinics():
        with use_clinic(c.clinic_id):
            ensure_indexes()
            clinic.migrate_from_milestone_1()


@asynccontextmanager
async def lifespan(app: FastAPI):
    set_up_logging()
    await run_in_threadpool(_prepare_databases)
    threads = get_settings().worker_threads
    worker = Worker(threads) if threads else None
    if worker:
        worker.start()
    yield
    if worker:
        await run_in_threadpool(worker.stop)
    await get_async_client().close()


app = FastAPI(title="Clinic AI Replier - Milestone 5", lifespan=lifespan)


# --- Who is asking -----------------------------------------------------------

def _token(request: Request) -> str:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return token if scheme.lower() == "bearer" else ""


async def signed_in(request: Request) -> Account:
    token = _token(request)
    account = await run_in_threadpool(auth.find_session, token) if token else None
    if account is None:
        raise HTTPException(401, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    enter_clinic(account.clinic_id)  # everything after this reads and writes only that clinic
    request.state.user = account
    return account


def _allow(*roles: Role):
    async def check(user: Annotated[Account, Depends(signed_in)]) -> Account:
        if user.must_change_password:
            raise HTTPException(403, "Please choose a new password first.")
        if user.role not in roles:
            raise HTTPException(403, "Your login can't do this.")
        if user.role == Role.DOCTOR:
            await run_in_threadpool(clinic.active_doctor, user.person_id)
        return user
    return Depends(check)


SignedInUser = Annotated[Account, Depends(signed_in)]
PatientUser = Annotated[Account, _allow(Role.PATIENT)]
DoctorUser = Annotated[Account, _allow(Role.DOCTOR)]
AdminUser = Annotated[Account, _allow(Role.ADMIN)]
StaffUser = Annotated[Account, _allow(Role.DOCTOR, Role.ADMIN)]
AnyUser = Annotated[Account, _allow(*Role)]


def _own_or_admin(user: Account, doctor_id: str) -> None:
    if user.role != Role.ADMIN and user.person_id != doctor_id:
        raise HTTPException(403, "You can only do this for yourself.")


# What the activity log says, by route. Signing in is recorded by app/auth.py.
ACTIVITY = {
    "post_message": "sent a message", "reply_to_proposal": "answered an appointment offer",
    "set_preference": "changed the preference", "open_file": "opened a file",
    "health_record": "opened a health record", "doctor_respond": "answered a message",
    "doctor_reject": "rejected a draft", "doctor_escalate": "escalated a message",
    "doctor_assign": "handed over a message", "change_review_rules": "changed the review rules",
    "create_department": "added a department", "create_doctor": "added a doctor", "edit_doctor": "changed a doctor",
    "activate_doctor": "switched a doctor on or off", "create_time_off": "added leave",
    "remove_time_off": "removed leave", "create_patient": "added a patient",
    "link_health_record": "linked a health record", "create_login": "created a login",
    "reset_login": "reset a password", "switch_login": "switched a login on or off",
    "new_password": "changed the password", "save_profile": "changed the profile", "sign_out": "signed out",
}


@app.middleware("http")
async def _log_request(request: Request, call_next) -> Response:
    """One line per request with its number, and an entry in the clinic's activity log."""
    request_id, began, status = uuid.uuid4().hex[:8], time.monotonic(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        user: Account | None = getattr(request.state, "user", None)
        route = request.scope.get("route")
        logger.info("request=%s user=%s %s %s status=%d ms=%d", request_id, user.username if user else "-",
                    request.method, getattr(route, "path", "?"), status, (time.monotonic() - began) * 1000)
        action = ACTIVITY.get(getattr(request.scope.get("endpoint"), "__name__", ""))
        if user and action:
            target = getattr(request.state, "target", " ".join(request.path_params.values()))
            try:
                with use_clinic(user.clinic_id):
                    await run_in_threadpool(auth.record, user, action, target, status < 400)
            except Exception:
                logger.exception("request=%s could not be written to the activity log", request_id)


@app.exception_handler(auth.NotSignedIn)
async def _wrong_password(_: Request, exc: auth.NotSignedIn) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=401)


@app.exception_handler(auth.TooManyAttempts)
async def _too_many(_: Request, exc: auth.TooManyAttempts) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=429)


@app.exception_handler(ehr.EhrError)
async def _ehr_down(_: Request, exc: ehr.EhrError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=502)


@app.exception_handler(clinic.NotFoundError)
async def _not_found(_: Request, exc: clinic.NotFoundError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404)


@app.exception_handler(clinic.ClinicRuleError)
async def _rule_broken(_: Request, exc: clinic.ClinicRuleError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=409)


@app.exception_handler(clinic.ForbiddenError)
async def _forbidden(_: Request, exc: clinic.ForbiddenError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=403)


@app.exception_handler(FileError)
async def _bad_file(_: Request, exc: FileError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=422)


def _check_dependencies() -> dict[str, str]:
    from app.rag.retriever import index_problem

    s = get_settings()
    checks = {}
    try:
        get_client().admin.command("ping")
        checks["mongodb"] = "ok"
        ready = clinic.list_departments() and clinic.list_doctors()
        checks["doctors"] = "ok" if ready else "none found. Run: python -m app.seed"
    except Exception as exc:
        checks["mongodb"] = f"unreachable: {type(exc).__name__}"
    try:
        tags = httpx.get(f"{s.ollama_base_url}/api/tags", timeout=5).raise_for_status().json()
        installed = {m["name"] for m in tags["models"]}
        missing = [m for m in (s.ollama_model, s.ollama_embedding_model)
                   if m not in installed and f"{m}:latest" not in installed]
        checks["ollama"] = f"missing models: {', '.join(missing)}" if missing else "ok"
    except Exception as exc:
        checks["ollama"] = f"unreachable at {s.ollama_base_url}: {type(exc).__name__}"
    checks["search_index"] = "ok"
    if checks["mongodb"] == "ok":
        for c in list_clinics():
            with use_clinic(c.clinic_id):
                if problem := index_problem():
                    checks["search_index"] = f"{c.name}: {problem}"
        checks["worker"] = "ok" if live_workers() else "none is running. Start: python -m app.worker"
    return checks


@app.get("/health")
async def health() -> dict:
    """Says what is missing: the first place to look on a new machine."""
    checks = await run_in_threadpool(_check_dependencies)
    ok = all(value == "ok" for value in checks.values())
    # The version shows at a glance whether an old backend is still running.
    return {"status": "ok" if ok else "degraded", "version": "milestone 5.2", "checks": checks}


# --- Logins ------------------------------------------------------------------

@app.post("/auth/login")
async def sign_in(payload: LoginIn) -> Session:
    return await run_in_threadpool(auth.login, payload.username, payload.password)


@app.get("/auth/me")
async def who_am_i(user: SignedInUser, request: Request) -> Session:
    return await run_in_threadpool(auth.resume, user, _token(request))


@app.get("/auth/clinics")
async def clinics() -> list[Clinic]:
    """For the registration form. Empty: patients can't register by themselves."""
    return await run_in_threadpool(list_clinics) if get_settings().allow_registration else []


@app.post("/auth/register")
async def register(payload: RegisterIn) -> Session:
    return await run_in_threadpool(auth.register, payload)


@app.post("/auth/password")
async def new_password(payload: PasswordIn, user: SignedInUser, request: Request) -> Account:
    await run_in_threadpool(auth.change_password, user, payload, _token(request))
    return user.model_copy(update={"must_change_password": False, "demo": False})


@app.get("/auth/profile")
async def my_profile(user: AnyUser) -> Profile:
    return await run_in_threadpool(auth.get_profile, user)


@app.put("/auth/profile")
async def save_profile(payload: ProfileIn, user: AnyUser) -> Account:
    return await run_in_threadpool(auth.save_profile, user, payload)


@app.post("/auth/logout")
async def sign_out(user: SignedInUser, request: Request) -> dict:
    await run_in_threadpool(auth.logout, _token(request))
    return {"signed_out": True}


# --- The bell ----------------------------------------------------------------

@app.get("/notifications")
async def my_notifications(user: AnyUser) -> list[Notification]:
    return await run_in_threadpool(notifications.list_notifications, user)


@app.post("/notifications/seen")
async def notifications_seen(payload: SeenIn, user: AnyUser) -> dict:
    await run_in_threadpool(notifications.mark_seen, user, payload.until)
    return {"seen": True}


@app.post("/notifications/clear")
async def clear_notifications(payload: SeenIn, user: AnyUser) -> dict:
    await run_in_threadpool(notifications.clear, user, payload.until)
    return {"cleared": True}


# --- Patients ----------------------------------------------------------------

@app.post("/messages")
async def post_message(payload: MessageIn, user: PatientUser, request: Request) -> MessagePatientView:
    emergency = has_red_flag(payload.text)
    # An emergency always gets through.
    if not emergency and await run_in_threadpool(count_unfinished, user.person_id) >= MAX_UNFINISHED:
        raise HTTPException(429, "We are still working on your last messages. Please wait a moment.")
    message_id = request.state.target = new_message_id()
    message = Message(
        message_id=message_id,
        patient_id=user.person_id,
        text=payload.text,
        attachments=await run_in_threadpool(save_files, payload.files, user.person_id, message_id),
        # Shown at once: a local model can take a while, an emergency can't wait.
        patient_notice=emergency_notice() if emergency else None,
        urgent=emergency,
    )
    await ainsert_message(message)  # a worker takes it from here
    return MessagePatientView.from_message(message)


@app.get("/messages")
async def get_patient_messages(user: PatientUser) -> list[MessagePatientView]:
    return [MessagePatientView.from_message(m) for m in await aget_messages_for_patient(user.person_id)]


@app.post("/messages/{message_id}/proposal")
async def reply_to_proposal(message_id: str, payload: ProposalReplyIn, user: PatientUser) -> MessagePatientView:
    """The patient's yes/no to an appointment offer. Only this changes bookings."""
    message = await run_in_threadpool(
        clinic.answer_proposal, message_id, user.person_id, payload.accept, payload.option
    )
    if message is None:
        raise HTTPException(409, "This offer is no longer open.")
    return MessagePatientView.from_message(message)


@app.get("/files")
async def patient_files(user: PatientUser) -> list[Attachment]:
    return await run_in_threadpool(list_patient_files, user.person_id)


@app.get("/files/{file_id}")
async def open_file(file_id: str, user: AnyUser) -> Response:
    """Patients: their own. Doctors: with a message they may see. Admins: none."""
    file = await run_in_threadpool(get_file, file_id)
    allowed = file is not None and (
        file.patient_id == user.person_id if user.role == Role.PATIENT else
        user.role == Role.DOCTOR and await run_in_threadpool(clinic.may_see_message, user.person_id, file.message_id))
    if not allowed:
        raise HTTPException(404, "Unknown file")
    # Never opened by the browser itself: a file from outside must not run as a page of ours.
    return Response(file.data, media_type=file.content_type, headers={
        "Content-Disposition": "attachment", "X-Content-Type-Options": "nosniff"})


@app.get("/preference")
async def get_preference(user: PatientUser) -> PreferenceIn:
    patient = await aget_patient(user.person_id)
    if patient is None:
        raise HTTPException(404, "Unknown patient")
    return PreferenceIn(doctor_id=patient.preferred_doctor_id,
                        department_id=patient.preferred_department_id)


@app.put("/preference")
async def set_preference(payload: PreferenceIn, user: PatientUser) -> PreferenceIn:
    if payload.doctor_id:
        await run_in_threadpool(clinic.active_doctor, payload.doctor_id)
        payload.department_id = None  # the doctor already implies it
    elif payload.department_id:
        known = await run_in_threadpool(clinic.list_departments)
        if payload.department_id not in {d.department_id for d in known}:
            raise HTTPException(404, f"Unknown department_id {payload.department_id}")
    await run_in_threadpool(
        set_patient_preference, user.person_id, payload.doctor_id, payload.department_id)
    return payload


# --- Review: the queue and what a doctor can do with a message ----------------

@app.get("/doctor/queue")
async def doctor_queue(user: DoctorUser) -> list[QueueItem]:
    """This doctor's messages, plus those shared with their department or with everyone."""
    return await run_in_threadpool(clinic.doctor_queue, user.person_id)


@app.get("/doctor/answered")
async def doctor_answered(user: DoctorUser) -> list[Message]:
    """The latest messages this doctor answered."""
    return await aget_answered_messages(user.person_id)


@app.get("/doctor/health-record/{message_id}")
async def health_record(message_id: str, user: DoctorUser) -> HealthRecord:
    """The external record of the patient who wrote this message."""
    message = await run_in_threadpool(clinic.may_see_message, user.person_id, message_id)
    patient = await aget_patient(message.patient_id) if message else None
    if patient is None or not patient.ehr_id:
        raise HTTPException(404, "This patient isn't linked to a health record. An admin can do that.")
    return await run_in_threadpool(ehr.read_record, patient.ehr_id)


@app.post("/doctor/respond/{message_id}")
async def doctor_respond(message_id: str, payload: DoctorRespondIn, user: DoctorUser) -> Message:
    payload.doctor_id = user.person_id
    return await run_in_threadpool(clinic.answer_message, message_id, payload)


@app.post("/doctor/reject/{message_id}")
async def doctor_reject(message_id: str, payload: RejectIn, user: DoctorUser) -> Message:
    payload.doctor_id = user.person_id
    return await run_in_threadpool(clinic.reject_draft, message_id, payload)


@app.post("/doctor/escalate/{message_id}")
async def doctor_escalate(message_id: str, payload: EscalateIn, user: DoctorUser) -> Message:
    payload.doctor_id = user.person_id
    return await run_in_threadpool(clinic.escalate, message_id, payload, emergency_notice())


@app.post("/doctor/assign/{message_id}")
async def doctor_assign(message_id: str, payload: AssignIn, user: DoctorUser) -> Message:
    payload.doctor_id = user.person_id
    return await run_in_threadpool(clinic.assign_message, message_id, payload)


@app.get("/review-rules")
async def review_rules(_: AdminUser) -> ReviewRules:
    return await run_in_threadpool(clinic.get_review_rules)


@app.put("/review-rules")
async def change_review_rules(payload: ReviewRules, _: AdminUser) -> ReviewRules:
    return await run_in_threadpool(clinic.save_review_rules, payload)


# --- Clinic setup: departments, doctors, leave ------------------------------

@app.get("/departments")
async def departments(_: AnyUser) -> list[Department]:
    return await run_in_threadpool(clinic.list_departments)


@app.post("/departments")
async def create_department(payload: DepartmentIn, _: AdminUser) -> Department:
    return await run_in_threadpool(clinic.add_department, payload)


@app.get("/doctors")
async def doctors(_: AnyUser) -> list[DoctorPublicView]:
    """For patients: active doctors, without leave details."""
    return await run_in_threadpool(clinic.public_doctors)


@app.get("/doctors/all")
async def all_doctors(user: StaffUser) -> list[Doctor]:
    """For staff: everyone, with their leave. A colleague's reason for it is private."""
    found = await run_in_threadpool(clinic.list_doctors, True)
    for d in found:
        if user.role != Role.ADMIN and d.doctor_id != user.person_id:
            for t in d.time_off:
                t.reason = ""
    return found


@app.post("/doctors")
async def create_doctor(payload: DoctorIn, _: AdminUser) -> Doctor:
    return await run_in_threadpool(clinic.add_doctor, payload)


@app.put("/doctors/{doctor_id}")
async def edit_doctor(doctor_id: str, payload: DoctorIn, _: AdminUser) -> Doctor:
    doctor = await run_in_threadpool(clinic.update_doctor, doctor_id, payload)
    await run_in_threadpool(auth.doctor_renamed, doctor_id, doctor.name)
    return doctor


@app.put("/doctors/{doctor_id}/active/{active}")
async def activate_doctor(doctor_id: str, active: bool, _: AdminUser) -> Doctor:
    return await run_in_threadpool(clinic.set_doctor_active, doctor_id, active)


@app.post("/doctors/{doctor_id}/time-off")
async def create_time_off(doctor_id: str, payload: TimeOffIn, user: StaffUser) -> Doctor:
    _own_or_admin(user, doctor_id)
    return await run_in_threadpool(clinic.add_time_off, doctor_id, payload)


@app.delete("/doctors/{doctor_id}/time-off/{time_off_id}")
async def remove_time_off(doctor_id: str, time_off_id: str, user: StaffUser) -> Doctor:
    _own_or_admin(user, doctor_id)
    return await run_in_threadpool(clinic.delete_time_off, doctor_id, time_off_id)


@app.get("/doctors/{doctor_id}/appointments")
async def doctor_appointments(doctor_id: str, user: StaffUser) -> list[DoctorAppointmentView]:
    _own_or_admin(user, doctor_id)
    return await run_in_threadpool(clinic.get_doctor_appointments, doctor_id)


# --- For admins --------------------------------------------------------------

def _staff_view(patient) -> PatientStaffView:
    return PatientStaffView(**patient.model_dump())


@app.get("/patients")
async def patients(_: AdminUser) -> list[PatientStaffView]:
    return [_staff_view(p) for p in await run_in_threadpool(list_patients)]


@app.post("/patients")
async def create_patient(payload: PatientIn, _: AdminUser) -> PatientStaffView:
    return _staff_view(await run_in_threadpool(add_patient, payload))


@app.put("/patients/{patient_id}/health-record")
async def link_health_record(patient_id: str, payload: EhrLinkIn, _: AdminUser) -> PatientStaffView:
    return _staff_view(await run_in_threadpool(ehr.link_patient, patient_id, payload.ehr_id))


@app.get("/accounts")
async def accounts(_: AdminUser) -> AccountList:
    return await run_in_threadpool(auth.list_accounts)


@app.post("/accounts")
async def create_login(payload: AccountIn, _: AdminUser, request: Request) -> NewPassword:
    request.state.target = payload.username
    return await run_in_threadpool(auth.create_account, payload)


@app.post("/accounts/{username}/reset")
async def reset_login(username: str, user: AdminUser) -> NewPassword:
    return await run_in_threadpool(auth.reset_password, user, username)


@app.put("/accounts/{username}/active/{active}")
async def switch_login(username: str, active: bool, user: AdminUser) -> Account:
    return await run_in_threadpool(auth.set_account_active, user, username, active)


@app.get("/activity")
async def activity(_: AdminUser) -> list[Activity]:
    return await run_in_threadpool(auth.list_activity)


@app.get("/system")
async def system(_: AdminUser) -> SystemStatus:
    return await run_in_threadpool(system_status)
