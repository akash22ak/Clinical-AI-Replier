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
from fastapi.responses import JSONResponse

from app import clinic
from app.config import get_settings
from app.data import (
    Department,
    DepartmentIn,
    Doctor,
    DoctorAppointmentView,
    DoctorIn,
    DoctorPublicView,
    DoctorRespondIn,
    Message,
    MessageIn,
    MessagePatientView,
    MessageStatus,
    PreferenceIn,
    ProposalReplyIn,
    TimeOffIn,
    WeeklySchedule,
)
from app.functions import (
    aget_answered_messages,
    aget_hitl_queue,
    aget_message,
    aget_messages_for_patient,
    aget_patient,
    ainsert_message,
    aupdate_message,
    ensure_indexes,
    get_async_client,
    get_client,
    new_message_id,
    set_patient_preference,
    visible_to,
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


app = FastAPI(title="Clinic AI Replier - Milestone 2", lifespan=lifespan)


@app.exception_handler(clinic.NotFoundError)
async def _not_found(_: Request, exc: clinic.NotFoundError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404)


@app.exception_handler(clinic.ClinicRuleError)
async def _rule_broken(_: Request, exc: clinic.ClinicRuleError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=409)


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
    return {"status": "ok" if ok else "degraded", "version": "milestone 2", "checks": checks}


async def _require_patient(patient_id: str) -> None:
    if await aget_patient(patient_id) is None:
        raise HTTPException(404, f"Unknown patient_id {patient_id}")


@app.post("/messages")
async def post_message(payload: MessageIn, background_tasks: BackgroundTasks) -> MessagePatientView:
    await _require_patient(payload.patient_id)
    message = Message(
        message_id=new_message_id(),
        patient_id=payload.patient_id,
        text=payload.text,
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


def _require_active_doctor(doctor_id: str) -> Doctor:
    doctor = clinic.get_doctor(doctor_id)
    if not doctor.active:
        raise HTTPException(403, f"{doctor.name} is not active.")
    return doctor


@app.get("/doctor/queue")
async def doctor_queue(doctor_id: str) -> list[Message]:
    """This doctor's messages, plus urgent and unassigned ones from anyone."""
    await run_in_threadpool(_require_active_doctor, doctor_id)
    return await aget_hitl_queue(doctor_id)


@app.get("/doctor/answered")
async def doctor_answered(doctor_id: str) -> list[Message]:
    """The latest messages this doctor answered."""
    await run_in_threadpool(_require_active_doctor, doctor_id)
    return await aget_answered_messages(doctor_id)


@app.post("/doctor/respond/{message_id}")
async def doctor_respond(message_id: str, payload: DoctorRespondIn) -> Message:
    doctor = await run_in_threadpool(_require_active_doctor, payload.doctor_id)
    message = await aget_message(message_id)
    if message is None:
        raise HTTPException(404, f"Unknown message_id {message_id}")
    if not visible_to(message, payload.doctor_id):
        raise HTTPException(403, f"This message is assigned to {message.assigned_doctor_name}.")

    edited = payload.final_response != (message.draft_response or "").strip()
    updates = {
        "final_response": payload.final_response,
        "resolved_by": payload.doctor_id,
        # Urgent messages can be answered by any doctor; show who really did.
        **clinic.assignment_fields(doctor),
        "edited": edited,
    }
    if edited:
        # Edited text may contradict the offer, so don't leave a Confirm button.
        updates["proposal"] = None
    if not await aupdate_message(
        message_id, updates,
        new_status=MessageStatus.HITL_RESOLVED, expected_status=MessageStatus.HITL_PENDING,
    ):
        raise HTTPException(409, "This message has already been resolved.")
    return await aget_message(message_id)


# --- Clinic setup: departments, doctors, schedules ---------------------------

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
    """For staff: everyone, with schedules and leave."""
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


@app.put("/doctors/{doctor_id}/schedule")
async def edit_schedule(doctor_id: str, payload: WeeklySchedule) -> Doctor:
    return await run_in_threadpool(clinic.set_schedule, doctor_id, payload)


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
        await run_in_threadpool(_require_active_doctor, payload.doctor_id)
        payload.department_id = None  # the doctor already implies it
    elif payload.department_id:
        known = await run_in_threadpool(clinic.list_departments)
        if payload.department_id not in {d.department_id for d in known}:
            raise HTTPException(404, f"Unknown department_id {payload.department_id}")
    await run_in_threadpool(
        set_patient_preference, patient_id, payload.doctor_id, payload.department_id)
    return payload
