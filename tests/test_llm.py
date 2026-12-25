import sqlite3

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from app import deid, functions, llm
from app.data import Intent, Message, MessageStatus, RiskLevel, ValidationResult
from app.llm import AppointmentRequest, IntentRiskResult, needs_hitl
from app.rag import generator, rag_pipeline
from app.rag.generator import DraftResult


def decide(intent=Intent.CLINIC_INFORMATION, risk=RiskLevel.LOW, conf=0.95, grounded=True):
    return needs_hitl(intent, risk, conf, grounded, min_confidence=0.7)


# --- routing policy ---

def test_routine_message_is_automatic():
    assert decide().needs_hitl is False and decide().reason is None


@pytest.mark.parametrize("intent", ["PRESCRIPTION_REFILL", "MEDICATION_QUESTION",
                                    "SYMPTOM_ESCALATION", "MEDICAL_ADVICE", "UNKNOWN"])
def test_clinical_intents_never_auto_send(intent):
    decision = decide(intent=Intent(intent), conf=0.99)
    assert decision.needs_hitl and decision.reason


def test_other_reasons():
    assert "MEDIUM" in decide(risk=RiskLevel.MEDIUM).reason
    assert "HIGH" in decide(risk=RiskLevel.HIGH).reason
    assert "0.50" in decide(conf=0.5).reason
    assert "grounded" in decide(grounded=False).reason
    assert decide(conf=0.7).needs_hitl is False  # at the threshold is not below it


# --- emergency wording ---

@pytest.mark.parametrize("text", [
    "I have chest pain since morning", "I can't breathe", "I can’t breathe properly",
    "Book me in, I have shortness of breath", "my father passed out", "I want to kill myself",
    "he is having a seizure", "difficulty breathing", "she is bleeding heavily",
])
def test_red_flags(text):
    assert llm.has_red_flag(text)


@pytest.mark.parametrize("text", [
    "What are your clinic timings?", "I want to reschedule my appointment",
    "Can you renew my Lipitor?", "Is there a break at lunch?",
])
def test_routine_text_has_no_red_flag(text):
    assert not llm.has_red_flag(text)


def test_red_flag_from_the_original_text_survives_masking(monkeypatch):
    monkeypatch.setattr(llm, "invoke_structured", lambda *a: result("GENERAL_QUERY"))
    assert llm.classify_intent_risk("I have <PERSON>", red_flag=True).risk == RiskLevel.HIGH


def result(intent, risk="LOW", conf=0.95):
    return IntentRiskResult(reasoning="r", intent=intent, intent_confidence=conf,
                            risk=risk, risk_confidence=conf)


def test_red_flag_overrides_a_low_score(monkeypatch):
    monkeypatch.setattr(llm, "invoke_structured", lambda *a: result("SCHEDULING"))
    assert llm.classify_intent_risk("book me in, I have chest pain").risk == RiskLevel.HIGH


# --- fail-safes ---

def boom(*a, **k):
    raise ConnectionError("ollama is down")


def test_classifier_and_validator_fail_safe(monkeypatch):
    monkeypatch.setattr(llm, "invoke_structured", boom)
    c = llm.classify_intent_risk("hello")
    assert (c.intent, c.risk) == (Intent.UNKNOWN, RiskLevel.HIGH)
    assert llm.validate_response("draft", []).grounded is False


def test_contradictory_validation_counts_as_ungrounded(monkeypatch):
    monkeypatch.setattr(llm, "invoke_structured",
                        lambda *a: ValidationResult(grounded=True, unsupported_claims=["x"]))
    assert llm.validate_response("draft", []).grounded is False


def test_validator_sees_appointment_details(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "invoke_structured",
                        lambda s, sys, human: seen.append(human) or ValidationResult(grounded=True))
    llm.validate_response("draft", ["ctx"], appointment_info="Monday 10 AM")
    assert "Monday 10 AM" in seen[0]


def test_structured_call_retries_once(monkeypatch):
    temps = []

    class Model:
        def __init__(self, t): self.t = t
        def with_structured_output(self, *a, **k): return self
        def invoke(self, _): return None if self.t == 0.0 else ValidationResult(grounded=True)

    monkeypatch.setattr(llm, "get_chat_model", lambda t: temps.append(t) or Model(t))
    assert llm.invoke_structured(ValidationResult, "s", "h").grounded is True
    assert temps == [0.0, 0.3]


# --- the whole graph, with the LLM calls faked ---

@pytest.fixture
def run(monkeypatch, tmp_path):
    conn = sqlite3.connect(tmp_path / "cp.sqlite", check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    graph = llm.build_graph(saver)
    monkeypatch.setattr(llm, "get_graph", lambda: graph)
    monkeypatch.setattr(deid, "deidentify", lambda t: deid.DeidResult(
        anonymized=t.replace("John Doe", "<PERSON>"), original=t))
    monkeypatch.setattr(rag_pipeline, "retrieve_clinic_context", lambda q: ["Open 9 to 5"])

    def _run(classified, text="hello", **answers):
        replies = {
            IntentRiskResult: classified,
            DraftResult: DraftResult(clinical_reasoning="c", draft_response="We open at 9.", source_citations=[]),
            ValidationResult: ValidationResult(grounded=True),
            **answers.get("replies", {}),
        }

        def fake(schema, system, human):
            if isinstance(replies[schema], Exception):
                raise replies[schema]
            return replies[schema]

        monkeypatch.setattr(llm, "invoke_structured", fake)
        monkeypatch.setattr(generator, "invoke_structured", fake)
        mid = functions.new_message_id()
        functions.insert_message(Message(message_id=mid, patient_id="P001", text=text))
        try:
            llm.run_workflow(mid, "P001")
        except Exception:
            if not answers.get("crashes"):
                raise
        return functions.get_message(mid)

    _run.conn = conn
    return _run


def test_clinic_question_is_auto_answered(run):
    m = run(result("CLINIC_INFORMATION"))
    assert (m.status, m.final_response, m.resolved_by) == (MessageStatus.AUTO_SENT, "We open at 9.", "AUTO")
    assert [e.status for e in m.status_history] == ["PENDING", "AUTO_SENT"]


def test_refill_goes_to_doctor_even_if_scored_low(run):
    m = run(result("PRESCRIPTION_REFILL"))
    assert m.status == MessageStatus.HITL_PENDING
    assert m.final_response is None and m.draft_response and "refill" in m.hitl_reason


def test_emergency_goes_to_doctor_with_a_notice(run):
    m = run(result("SYMPTOM_ESCALATION"), text="I have chest pain")
    assert (m.status, m.risk) == (MessageStatus.HITL_PENDING, RiskLevel.HIGH)
    assert "112" in m.patient_notice


def request(action, day="", at=""):
    return {AppointmentRequest: AppointmentRequest(
        reasoning="r", action=action, preferred_date=day, preferred_time=at)}


def test_booking_request_makes_an_offer_but_books_nothing(run, db):
    m = run(result("SCHEDULING"), replies=request("BOOK"))
    assert m.status == MessageStatus.AUTO_SENT
    assert m.proposal.action == "BOOK" and m.proposal.start.tzinfo is not None
    assert "isn't booked yet" in m.final_response
    assert db["appointments"].count_documents({}) == 0
    assert functions.answer_proposal(m.message_id, "P001", True).proposal.status == "CONFIRMED"
    assert db["appointments"].count_documents({"status": "BOOKED"}) == 1


def test_general_appointment_question_uses_clinic_information(run):
    m = run(result("SCHEDULING"), replies=request("OTHER"))
    assert m.final_response == "We open at 9." and m.proposal is None


@pytest.mark.parametrize("schema,intent", [(DraftResult, "CLINIC_INFORMATION"), (AppointmentRequest, "SCHEDULING")])
def test_failed_draft_keeps_classification_and_goes_to_doctor(run, schema, intent):
    m = run(result(intent), replies={schema: ConnectionError("ollama is down")})
    assert m.status == MessageStatus.HITL_PENDING
    assert m.intent == intent and "ollama is down" in m.hitl_reason


def test_crash_goes_to_doctor(run, monkeypatch):
    monkeypatch.setattr(deid, "deidentify", boom)
    m = run(result("CLINIC_INFORMATION"), crashes=True)
    assert m.status == MessageStatus.HITL_PENDING and "ollama is down" in m.hitl_reason


def test_crash_after_sending_does_not_reopen_the_message(run, monkeypatch):
    m = run(result("CLINIC_INFORMATION"))
    assert functions.fail_to_hitl(m.message_id, "late crash") is False
    assert functions.get_message(m.message_id).status == MessageStatus.AUTO_SENT


def test_checkpoints_never_contain_the_raw_text(run):
    run(result("CLINIC_INFORMATION"), text="I am John Doe")
    dump = "\n".join(run.conn.iterdump())
    rows = run.conn.execute("select checkpoint, metadata from checkpoints").fetchall()
    rows += run.conn.execute("select value, channel from writes").fetchall()
    blob = b"".join(x if isinstance(x, bytes) else str(x).encode() for r in rows for x in r)
    assert b"<PERSON>" in blob
    assert b"John Doe" not in blob and "John Doe" not in dump
