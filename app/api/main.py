"""
FastAPI backend. Run with:
    uvicorn app.api.main:app --reload --port 8000
"""
from datetime import datetime

from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.db.crud import (
    get_hitl_queue,
    get_message,
    get_messages_for_patient,
    get_patient,
    insert_message,
    update_message,
)
from app.db.ids import new_message_id
from app.db.mongo import ensure_indexes
from app.graph.workflow import run_workflow
from app.models.schemas import DoctorRespondIn, Message, MessageIn, MessageStatus

app = FastAPI(title="Clinic AI Replier - Milestone 1")


@app.on_event("startup")
def on_startup() -> None:
    ensure_indexes()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/messages", response_model=Message)
def post_message(payload: MessageIn, background_tasks: BackgroundTasks) -> Message:
    if get_patient(payload.patient_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown patient_id {payload.patient_id}")

    message = Message(
        message_id=new_message_id(),
        patient_id=payload.patient_id,
        text=payload.text,
        status=MessageStatus.PENDING,
    )
    insert_message(message)

    # FR-06 background processing: the LangGraph workflow runs after the
    # HTTP response is returned; the patient UI polls GET /messages for the
    # eventual AUTO_SENT / HITL_PENDING -> HITL_RESOLVED transition.
    background_tasks.add_task(
        run_workflow, message.message_id, message.patient_id, message.text
    )

    return message


@app.get("/messages/{patient_id}")
def get_patient_messages(patient_id: str) -> list[dict]:
    if get_patient(patient_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown patient_id {patient_id}")
    return get_messages_for_patient(patient_id)


@app.get("/doctor/queue")
def doctor_queue() -> list[dict]:
    return get_hitl_queue()


@app.post("/doctor/respond/{message_id}")
def doctor_respond(message_id: str, payload: DoctorRespondIn) -> dict:
    existing = get_message(message_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Unknown message_id {message_id}")
    if existing["status"] != MessageStatus.HITL_PENDING.value:
        raise HTTPException(
            status_code=409,
            detail=f"Message {message_id} is not pending HITL review (status={existing['status']}).",
        )

    edited = payload.final_response.strip() != (existing.get("draft_response") or "").strip()
    update_message(
        message_id,
        {
            "status": MessageStatus.HITL_RESOLVED.value,
            "final_response": payload.final_response,
            "resolved_by": payload.doctor_id,
            "edited": edited,
        },
    )
    return get_message(message_id)
