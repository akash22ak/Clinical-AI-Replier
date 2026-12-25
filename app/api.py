"""
FastAPI backend:
    uvicorn app.api:app --reload --port 8000

Routes are async and use the async DB helpers. The pipeline and the
confirm-appointment step are synchronous, so they run in worker threads.
"""
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.data import (
    DoctorRespondIn,
    Message,
    MessageIn,
    MessagePatientView,
    MessageStatus,
    ProposalReplyIn,
)
from app.functions import (
    aget_hitl_queue,
    aget_message,
    aget_messages_for_patient,
    aget_patient,
    ainsert_message,
    answer_proposal,
    aupdate_message,
    ensure_indexes,
    get_async_client,
    get_client,
    new_message_id,
    recover_interrupted_messages,
)
from app.llm import emergency_notice, has_red_flag, run_workflow

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(ensure_indexes)
    recovered = await run_in_threadpool(recover_interrupted_messages)
    if recovered:
        logger.warning("Moved %d interrupted message(s) to the doctor queue", recovered)
    yield
    await get_async_client().close()


app = FastAPI(title="Clinic AI Replier - Milestone 1", lifespan=lifespan)


def _check_dependencies() -> dict[str, str]:
    from app.rag.retriever import index_problem

    s = get_settings()
    checks = {}
    try:
        get_client().admin.command("ping")
        checks["mongodb"] = "ok"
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
    return {"status": "ok" if ok else "degraded", "checks": checks}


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
        answer_proposal, message_id, payload.patient_id, payload.accept
    )
    if message is None:
        raise HTTPException(409, "This offer is no longer open.")
    return MessagePatientView.from_message(message)


@app.get("/doctor/queue")
async def doctor_queue() -> list[Message]:
    return await aget_hitl_queue()


@app.post("/doctor/respond/{message_id}")
async def doctor_respond(message_id: str, payload: DoctorRespondIn) -> Message:
    if payload.doctor_id != get_settings().doctor_id:
        raise HTTPException(403, f"Unknown doctor_id {payload.doctor_id}")
    message = await aget_message(message_id)
    if message is None:
        raise HTTPException(404, f"Unknown message_id {message_id}")

    edited = payload.final_response != (message.draft_response or "").strip()
    updates = {
        "final_response": payload.final_response,
        "resolved_by": payload.doctor_id,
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
