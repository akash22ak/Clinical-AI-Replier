"""
FastAPI backend:
    uvicorn app.api:app --port 8000

Message routes use the async DB helpers. The pipeline and everything in
app/clinic.py are synchronous, so they run in worker threads.
"""
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from app import clinic
from app.config import get_settings
from app.data import (
    AssignIn,
    Attachment,
    Department,
    DepartmentIn,
    Doctor,
    DoctorAppointmentView,
    DoctorIn,
    DoctorPublicView,
    DoctorRespondIn,
    EscalateIn,
    Message,
    MessageIn,
    MessagePatientView,
    PreferenceIn,
    ProposalReplyIn,
    QueueItem,
    RejectIn,
    ReviewRules,
    StoredFile,
    TimeOffIn,
)
from app.functions import (
    FileError,
    aget_answered_messages,
    aget_messages_for_patient,
    aget_patient,
    ainsert_message,
    ensure_indexes,
    get_async_client,
    get_client,
    get_file,
    list_patient_files,
    new_message_id,
    save_files,
    set_patient_preference,
)
from app.llm import emergency_notice, has_red_flag, run_workflow

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(ensure_indexes)
    await run_in_threadpool(clinic.migrate_from_milestone_1)
    recovered = await run_in_threadpool(clinic.recover_after_restart)
    if recovered:
        logger.warning("Moved %d interrupted message(s) to the doctor queue", recovered)
    yield
    await get_async_client().close()


app = FastAPI(title="Clinic AI Replier - Milestone 4", lifespan=lifespan)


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
    checks["search_index"] = index_problem() or "ok"
    return checks


@app.get("/health")
async def health() -> dict:
    """Says what is missing: the first place to look on a new machine."""
    checks = await run_in_threadpool(_check_dependencies)
    ok = all(value == "ok" for value in checks.values())
    # The version shows at a glance whether an old backend is still running.
    return {"status": "ok" if ok else "degraded", "version": "milestone 4.1", "checks": checks}


async def _require_patient(patient_id: str) -> None:
    if await aget_patient(patient_id) is None:
        raise HTTPException(404, f"Unknown patient_id {patient_id}")


@app.post("/messages")
async def post_message(payload: MessageIn, background_tasks: BackgroundTasks) -> MessagePatientView:
    await _require_patient(payload.patient_id)
    message_id = new_message_id()
    message = Message(
        message_id=message_id,
        patient_id=payload.patient_id,
        text=payload.text,
        attachments=await run_in_threadpool(save_files, payload.files, payload.patient_id, message_id),
        # Shown at once: a local model can take a while, an emergency can't wait.
        patient_notice=emergency_notice() if has_red_flag(payload.text) else None,
    )
    await ainsert_message(message)
    background_tasks.add_task(run_workflow, message.message_id, message.patient_id)
    return MessagePatientView.from_message(message)


@app.get("/messages/{patient_id}")
async def get_patient_messages(patient_id: str) -> list[MessagePatientView]:
    await _require_patient(patient_id)
    return [MessagePatientView.from_message(m) for m in await aget_messages_for_patient(patient_id)]


@app.post("/messages/{message_id}/proposal")
async def reply_to_proposal(message_id: str, payload: ProposalReplyIn) -> MessagePatientView:
    """The patient's yes/no to an appointment offer. Only this changes bookings."""
    message = await run_in_threadpool(
        clinic.answer_proposal, message_id, payload.patient_id, payload.accept, payload.option
    )
    if message is None:
        raise HTTPException(409, "This offer is no longer open.")
    return MessagePatientView.from_message(message)


def _download(file: StoredFile) -> Response:
    # Never opened by the browser itself: a file from outside must not run as a page of ours.
    return Response(file.data, media_type=file.content_type, headers={
        "Content-Disposition": "attachment", "X-Content-Type-Options": "nosniff"})


@app.get("/patients/{patient_id}/files")
async def patient_files(patient_id: str) -> list[Attachment]:
    await _require_patient(patient_id)
    return await run_in_threadpool(list_patient_files, patient_id)


@app.get("/patients/{patient_id}/files/{file_id}")
async def patient_file(patient_id: str, file_id: str) -> Response:
    file = await run_in_threadpool(get_file, file_id)
    if file is None or file.patient_id != patient_id:
        raise HTTPException(404, "Unknown file")
    return _download(file)


# --- Review: the queue and what a doctor can do with a message ----------------

@app.get("/doctor/queue")
async def doctor_queue(doctor_id: str) -> list[QueueItem]:
    """This doctor's messages, plus those shared with their department or with everyone."""
    return await run_in_threadpool(clinic.doctor_queue, doctor_id)


@app.get("/doctor/answered")
async def doctor_answered(doctor_id: str) -> list[Message]:
    """The latest messages this doctor answered."""
    await run_in_threadpool(clinic.active_doctor, doctor_id)
    return await aget_answered_messages(doctor_id)


@app.get("/doctor/files/{file_id}")
async def doctor_file(file_id: str, doctor_id: str) -> Response:
    await run_in_threadpool(clinic.active_doctor, doctor_id)
    file = await run_in_threadpool(get_file, file_id)
    if file is None:
        raise HTTPException(404, "Unknown file")
    return _download(file)


@app.post("/doctor/respond/{message_id}")
async def doctor_respond(message_id: str, payload: DoctorRespondIn) -> Message:
    return await run_in_threadpool(clinic.answer_message, message_id, payload)


@app.post("/doctor/reject/{message_id}")
async def doctor_reject(message_id: str, payload: RejectIn) -> Message:
    return await run_in_threadpool(clinic.reject_draft, message_id, payload)


@app.post("/doctor/escalate/{message_id}")
async def doctor_escalate(message_id: str, payload: EscalateIn) -> Message:
    return await run_in_threadpool(clinic.escalate, message_id, payload, emergency_notice())


@app.post("/doctor/assign/{message_id}")
async def doctor_assign(message_id: str, payload: AssignIn) -> Message:
    return await run_in_threadpool(clinic.assign_message, message_id, payload)


@app.get("/review-rules")
async def review_rules() -> ReviewRules:
    return await run_in_threadpool(clinic.get_review_rules)


@app.put("/review-rules")
async def change_review_rules(payload: ReviewRules) -> ReviewRules:
    return await run_in_threadpool(clinic.save_review_rules, payload)


# --- Clinic setup: departments, doctors, leave ------------------------------

@app.get("/departments")
async def departments() -> list[Department]:
    return await run_in_threadpool(clinic.list_departments)


@app.post("/departments")
async def create_department(payload: DepartmentIn) -> Department:
    return await run_in_threadpool(clinic.add_department, payload)


@app.get("/doctors")
async def doctors() -> list[DoctorPublicView]:
    """For patients: active doctors, without leave details."""
    return await run_in_threadpool(clinic.public_doctors)


@app.get("/doctors/all")
async def all_doctors() -> list[Doctor]:
    """For staff: everyone, with their leave."""
    return await run_in_threadpool(clinic.list_doctors, True)


@app.post("/doctors")
async def create_doctor(payload: DoctorIn) -> Doctor:
    return await run_in_threadpool(clinic.add_doctor, payload)


@app.put("/doctors/{doctor_id}")
async def edit_doctor(doctor_id: str, payload: DoctorIn) -> Doctor:
    return await run_in_threadpool(clinic.update_doctor, doctor_id, payload)


@app.put("/doctors/{doctor_id}/active/{active}")
async def activate_doctor(doctor_id: str, active: bool) -> Doctor:
    return await run_in_threadpool(clinic.set_doctor_active, doctor_id, active)


@app.post("/doctors/{doctor_id}/time-off")
async def create_time_off(doctor_id: str, payload: TimeOffIn) -> Doctor:
    return await run_in_threadpool(clinic.add_time_off, doctor_id, payload)


@app.delete("/doctors/{doctor_id}/time-off/{time_off_id}")
async def remove_time_off(doctor_id: str, time_off_id: str) -> Doctor:
    return await run_in_threadpool(clinic.delete_time_off, doctor_id, time_off_id)


@app.get("/doctors/{doctor_id}/appointments")
async def doctor_appointments(doctor_id: str) -> list[DoctorAppointmentView]:
    return await run_in_threadpool(clinic.get_doctor_appointments, doctor_id)


@app.get("/patients/{patient_id}/preference")
async def get_preference(patient_id: str) -> PreferenceIn:
    patient = await aget_patient(patient_id)
    if patient is None:
        raise HTTPException(404, f"Unknown patient_id {patient_id}")
    return PreferenceIn(doctor_id=patient.preferred_doctor_id,
                        department_id=patient.preferred_department_id)


@app.put("/patients/{patient_id}/preference")
async def set_preference(patient_id: str, payload: PreferenceIn) -> PreferenceIn:
    await _require_patient(patient_id)
    if payload.doctor_id:
        await run_in_threadpool(clinic.active_doctor, payload.doctor_id)
        payload.department_id = None  # the doctor already implies it
    elif payload.department_id:
        known = await run_in_threadpool(clinic.list_departments)
        if payload.department_id not in {d.department_id for d in known}:
            raise HTTPException(404, f"Unknown department_id {payload.department_id}")
    await run_in_threadpool(
        set_patient_preference, patient_id, payload.doctor_id, payload.department_id)
    return payload
