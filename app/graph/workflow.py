"""
The LangGraph workflow (Milestone 1's core orchestration).

Node list (matches the architecture diagram in the TDD):
    fetch_context -> deidentify -> classify_intent_risk -> route
        -> (rag_retrieve | appointment_lookup)
        -> generate_response -> validate -> route
        -> (auto_finalize | hitl_queue) -> persist

Design note on de-identification scope: the patient's free-text message is
masked before any LLM call (FR-03). The appointment_info block, by contrast,
is system-generated from MongoDB and only ever includes date/time/status
(never patient name/phone/email), so it doesn't carry raw PII and isn't
run through Presidio -- masking it would also strip the DATE_TIME the LLM
actually needs to answer scheduling questions.
"""
from datetime import datetime, timezone
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from app.appointments.scheduler import find_first_available_slot
from app.config import get_settings
from app.db.crud import get_appointment_for_patient, get_patient, update_message
from app.deid.presidio_wrapper import deidentify as presidio_deidentify
from app.graph.routing_policy import needs_hitl
from app.llm.intent_risk import classify_intent_risk
from app.llm.response_gen import generate_response
from app.llm.validation import validate_response
from app.models.schemas import Intent, MessageStatus, RiskLevel
from app.rag.chroma_store import retrieve_clinic_context

APPOINTMENT_INTENTS = {Intent.SCHEDULING, Intent.CANCELLATION}
DOCTOR_ID = "D001"  # single doctor for Milestone 1 (see Assumptions)


class GraphState(TypedDict, total=False):
    message_id: str
    patient_id: str
    raw_text: str

    deidentified_text: str
    patient_exists: bool

    intent: str
    intent_confidence: float
    risk: str
    risk_confidence: float

    context_chunks: list[str]
    appointment_info: str

    draft_response: str
    clinical_reasoning: str
    source_citations: list[str]

    grounded: bool
    unsupported_claims: list[str]

    status: str
    final_response: str
    resolved_by: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def node_fetch_context(state: GraphState) -> GraphState:
    patient = get_patient(state["patient_id"])
    return {"patient_exists": patient is not None}


def node_deidentify(state: GraphState) -> GraphState:
    return {"deidentified_text": presidio_deidentify(state["raw_text"])}


def node_classify(state: GraphState) -> GraphState:
    result = classify_intent_risk(state["deidentified_text"])
    return {
        "intent": result.intent.value,
        "intent_confidence": result.intent_confidence,
        "risk": result.risk.value,
        "risk_confidence": result.risk_confidence,
    }


def route_after_classify(state: GraphState) -> Literal["appointment_lookup", "rag_retrieve"]:
    if state["intent"] in {i.value for i in APPOINTMENT_INTENTS}:
        return "appointment_lookup"
    return "rag_retrieve"


def node_rag_retrieve(state: GraphState) -> GraphState:
    chunks = retrieve_clinic_context(state["deidentified_text"])
    return {"context_chunks": chunks, "appointment_info": ""}


def node_appointment_lookup(state: GraphState) -> GraphState:
    # Also pull the small set of policy chunks relevant to scheduling so the
    # generator has both the patient's specific slot AND the general rules.
    chunks = retrieve_clinic_context("appointment rules booking rescheduling")

    existing = get_appointment_for_patient(state["patient_id"])
    slot = find_first_available_slot(DOCTOR_ID, earliest=datetime.now(timezone.utc))

    lines = []
    if existing:
        lines.append(f"Existing appointment: {existing['start']} - {existing['end']} ({existing['status']})")
    if slot:
        lines.append(f"Next available slot: {slot[0]} - {slot[1]}")
    else:
        lines.append("No available slot found in the next 14 days.")

    return {"context_chunks": chunks, "appointment_info": "\n".join(lines)}


def node_generate_response(state: GraphState) -> GraphState:
    result = generate_response(
        deidentified_text=state["deidentified_text"],
        intent=state["intent"],
        context_chunks=state.get("context_chunks", []),
        appointment_info=state.get("appointment_info") or None,
    )
    return {
        "draft_response": result.draft_response,
        "clinical_reasoning": result.clinical_reasoning,
        "source_citations": result.source_citations,
    }


def node_validate(state: GraphState) -> GraphState:
    result = validate_response(state["draft_response"], state.get("context_chunks", []))
    return {"grounded": result.grounded, "unsupported_claims": result.unsupported_claims}


def route_after_validate(state: GraphState) -> Literal["auto_finalize", "hitl_queue"]:
    settings = get_settings()
    route_to_hitl = needs_hitl(
        risk=RiskLevel(state["risk"]),
        risk_confidence=state["risk_confidence"],
        grounded=state["grounded"],
        min_confidence=settings.risk_hitl_min_confidence,
    )
    return "hitl_queue" if route_to_hitl else "auto_finalize"


def node_auto_finalize(state: GraphState) -> GraphState:
    return {
        "status": MessageStatus.AUTO_SENT.value,
        "final_response": state["draft_response"],
        "resolved_by": "AUTO",
    }


def node_hitl_queue(state: GraphState) -> GraphState:
    return {"status": MessageStatus.HITL_PENDING.value}


def node_persist(state: GraphState) -> GraphState:
    updates = {
        "intent": state.get("intent"),
        "intent_confidence": state.get("intent_confidence"),
        "risk": state.get("risk"),
        "risk_confidence": state.get("risk_confidence"),
        "draft_response": state.get("draft_response"),
        "clinical_reasoning": state.get("clinical_reasoning"),
        "source_citations": state.get("source_citations", []),
        "validation": {
            "grounded": state.get("grounded"),
            "unsupported_claims": state.get("unsupported_claims", []),
        },
        "status": state["status"],
        "final_response": state.get("final_response"),
        "resolved_by": state.get("resolved_by"),
    }
    update_message(state["message_id"], updates)
    return {}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("fetch_context", node_fetch_context)
    graph.add_node("deidentify", node_deidentify)
    graph.add_node("classify_intent_risk", node_classify)
    graph.add_node("rag_retrieve", node_rag_retrieve)
    graph.add_node("appointment_lookup", node_appointment_lookup)
    graph.add_node("generate_response", node_generate_response)
    graph.add_node("validate", node_validate)
    graph.add_node("auto_finalize", node_auto_finalize)
    graph.add_node("hitl_queue", node_hitl_queue)
    graph.add_node("persist", node_persist)

    graph.set_entry_point("fetch_context")
    graph.add_edge("fetch_context", "deidentify")
    graph.add_edge("deidentify", "classify_intent_risk")

    graph.add_conditional_edges(
        "classify_intent_risk",
        route_after_classify,
        {"appointment_lookup": "appointment_lookup", "rag_retrieve": "rag_retrieve"},
    )
    graph.add_edge("appointment_lookup", "generate_response")
    graph.add_edge("rag_retrieve", "generate_response")
    graph.add_edge("generate_response", "validate")

    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"auto_finalize": "auto_finalize", "hitl_queue": "hitl_queue"},
    )
    graph.add_edge("auto_finalize", "persist")
    graph.add_edge("hitl_queue", "persist")
    graph.add_edge("persist", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_workflow(message_id: str, patient_id: str, raw_text: str) -> dict:
    graph = get_graph()
    return graph.invoke(
        {"message_id": message_id, "patient_id": patient_id, "raw_text": raw_text}
    )
