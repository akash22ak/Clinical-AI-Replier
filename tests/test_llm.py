import sqlite3
from datetime import date, timedelta

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from app import clinic, deid, functions, llm
from app.data import Intent, Message, MessageStatus, RiskLevel, ValidationResult, utcnow
from app.llm import ExtractedRequest, IntentRiskResult, needs_hitl
from app.rag import generator, rag_pipeline
from app.rag.generator import DraftResult
from app.rag.rag_pipeline import RerankResult
from langchain_core.documents import Document


def decide(intent=Intent.CLINIC_INFORMATION, risk=RiskLevel.LOW, conf=0.95, grounded=True,
           intent_conf=0.95, **extra):
    return needs_hitl(intent, risk, intent_conf, conf, grounded,
                      min_intent_confidence=0.6, min_risk_confidence=0.7, **extra)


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
    assert "Intent confidence 0.55" in decide(intent_conf=0.55).reason
    assert "symptom or medicine" in decide(clinical_wording=True).reason
    assert "attached a file" in decide(has_files=True).reason
    assert "doesn't answer" in decide(answered=False).reason
    assert decide(intent=Intent.GENERAL_QUERY, answered=False).needs_hitl is False  # "Thank you!"
    assert decide(conf=0.7).needs_hitl is False  # at the threshold is not below it


def test_the_clinic_can_only_make_the_review_stricter():
    extra = {"review_intents": [Intent.CLINIC_INFORMATION]}
    assert "review rules" in decide(**extra).reason
    assert decide(intent=Intent.SCHEDULING, **extra).needs_hitl is False
    assert "Prescription" in decide(intent=Intent.PRESCRIPTION_REFILL, review_intents=[]).reason


# --- emergency wording ---

@pytest.mark.parametrize("text", [
    "I have chest pain since morning", "I can't breathe", "I can’t breathe properly",
    "Book me in, I have shortness of breath", "my father passed out", "I want to kill myself",
    "a tight feeling in my chest and my left arm is numb", "chest feels very heavy",
    "sudden numbness in her left arm", "he is having a seizure", "difficulty breathing", "she is bleeding heavily",
])
def test_red_flags(text):
    assert llm.has_red_flag(text)


@pytest.mark.parametrize("text", [
    "What are your clinic timings?", "I want to reschedule my appointment",
    "Can you renew my Lipitor?", "Is there a break at lunch?",
    "Do you have a chest specialist?", "I am under pressure at work, can I book for Monday?",
])
def test_routine_text_has_no_red_flag(text):
    assert not llm.has_red_flag(text)


@pytest.mark.parametrize("text,clinical", [
    ("What time do you open? I keep throwing up", True), ("he has a high temperature", True),
    ("does it have side effects", True), ("I ran out of my medicine", True),
    ("Who works in General Medicine?", False), ("How do refills work?", False), ("When do you open?", False),
])
def test_clinical_wording(text, clinical):
    assert llm.has_clinical_wording(text) is clinical


def test_red_flag_from_the_original_text_survives_masking(monkeypatch):
    monkeypatch.setattr(llm, "invoke_structured", lambda *a: result("GENERAL_QUERY"))
    assert llm.classify_intent_risk("I have <PERSON>", red_flag=True).risk == RiskLevel.HIGH


def result(intent, risk="LOW", conf=0.95, department="", query=""):
    return IntentRiskResult(reasoning="r", search_query=query, intent=intent, intent_confidence=conf,
                            risk=risk, risk_confidence=conf, department=department)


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
    # Like the real one, the fake masks doctors' names too unless they are kept.
    monkeypatch.setattr(deid, "_mask", lambda t: t.replace("John Doe", "<PERSON>").replace("Rao", "<PERSON>"))
    monkeypatch.setattr(rag_pipeline, "search", lambda queries: _run.queries.append(queries) or [
        Document(page_content="Visiting\nOpen 9 to 5", metadata={"title": "Visiting"}),
        Document(page_content="Policies\nNo smoking", metadata={"title": "Policies"})])

    def _run(classified, text="hello", **answers):
        replies = {
            IntentRiskResult: classified,
            DraftResult: DraftResult(clinical_reasoning="c", answered=True, draft_response="We open at 9.",
                                     source_citations=["visiting", "Made up"]),
            RerankResult: RerankResult(relevant_passages=[1, 4]),
            ValidationResult: ValidationResult(grounded=True),
            **answers.get("replies", {}),
        }

        def fake(schema, system, human):
            _run.prompts.append((schema, system, human))
            if isinstance(replies[schema], Exception):
                raise replies[schema]
            return replies[schema]

        monkeypatch.setattr(llm, "invoke_structured", fake)
        monkeypatch.setattr(generator, "invoke_structured", fake)
        monkeypatch.setattr(rag_pipeline, "invoke_structured", fake)
        mid = functions.new_message_id()
        functions.insert_message(Message(
            message_id=mid, patient_id="P001", text=text, attachments=answers.get("attachments", [])))
        try:
            llm.run_workflow(mid, "P001")
        except Exception:
            if not answers.get("crashes"):
                raise
        return functions.get_message(mid)

    _run.conn, _run.prompts, _run.queries = conn, [], []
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


def request(action, day="", at="", doctor=""):
    return {ExtractedRequest: ExtractedRequest(
        reasoning="r", action=action, preferred_date=day, preferred_time=at, doctor_id=doctor)}


def test_booking_request_makes_an_offer_but_books_nothing(run, db):
    m = run(result("SCHEDULING"), text="general physician please", replies=request("BOOK"))
    assert m.status == MessageStatus.AUTO_SENT
    assert m.proposal.action == "BOOK" and m.proposal.options[0].start.tzinfo is not None
    assert "Nothing is booked yet" in m.final_response
    assert db["appointments"].count_documents({}) == 0
    assert clinic.answer_proposal(m.message_id, "P001", True).proposal.status == "CONFIRMED"
    assert db["appointments"].count_documents({"status": "BOOKED"}) == 1


def test_the_named_doctor_reaches_the_llm_and_the_offer(run):
    m = run(result("SCHEDULING"), text="I am John Doe, I want dr rao", replies=request("BOOK", doctor="D003"))
    human = next(h for s, _, h in run.prompts if s is ExtractedRequest)
    assert "Dr. Kavya Rao (D003)" in human and "John Doe" not in human
    assert [o.doctor_id for o in m.proposal.options] == ["D003"]


def test_the_llm_cannot_choose_a_doctor_nobody_named(run):
    m = run(result("SCHEDULING"), replies=request("BOOK", doctor="D005"))
    assert m.proposal is None and m.final_response.startswith("Which department or doctor")
    m = run(result("SCHEDULING"), text="from Dr. Rao to Dr. Mehta", replies=request("BOOK", doctor="D004"))
    assert [o.doctor_id for o in m.proposal.options] == ["D004"]


def test_department_decides_whose_queue_it_joins(run):
    m = run(result("SYMPTOM_ESCALATION", "MEDIUM", department="dermatology"), text="itchy spots")
    assert (m.department_id, m.assigned_doctor_id, m.assigned_doctor_name) == (
        "dermatology", "D003", "Dr. Kavya Rao")
    m = run(result("SYMPTOM_ESCALATION", "MEDIUM", department="dermatology"), text="my knee hurts")
    assert m.department_id == "orthopedics"  # a clear word beats the model
    assert any("dermatology: Skin" in s for _, s, _ in run.prompts)


def test_an_answered_message_is_nobodys_task(run):
    assert run(result("CLINIC_INFORMATION")).assigned_doctor_id is None


def test_replies_use_live_doctor_records(run):
    run(result("CLINIC_INFORMATION"))
    human = next(h for s, _, h in run.prompts if s is DraftResult)
    assert "Open 9 to 5" in human and "Dr. Neha Kapoor" in human


def test_general_appointment_question_uses_clinic_information(run):
    m = run(result("SCHEDULING"), replies=request("OTHER"))
    assert m.final_response == "We open at 9." and m.proposal is None


@pytest.mark.parametrize("schema,intent", [(DraftResult, "CLINIC_INFORMATION"), (ExtractedRequest, "SCHEDULING")])
def test_failed_draft_keeps_classification_and_goes_to_doctor(run, schema, intent):
    m = run(result(intent), replies={schema: ConnectionError("ollama is down")})
    assert m.status == MessageStatus.HITL_PENDING
    assert m.intent == intent and "ollama is down" in m.hitl_reason


def test_crash_goes_to_doctor(run, monkeypatch):
    monkeypatch.setattr(deid, "_mask", boom)
    m = run(result("CLINIC_INFORMATION"), crashes=True)
    assert m.status == MessageStatus.HITL_PENDING and "ollama is down" in m.hitl_reason


def test_crash_after_sending_does_not_reopen_the_message(run, monkeypatch):
    m = run(result("CLINIC_INFORMATION"))
    assert clinic.fail_to_hitl(m.message_id, "late crash") is False
    assert functions.get_message(m.message_id).status == MessageStatus.AUTO_SENT


def test_checkpoints_never_contain_the_raw_text(run):
    run(result("CLINIC_INFORMATION"), text="I am John Doe")
    dump = "\n".join(run.conn.iterdump())
    rows = run.conn.execute("select checkpoint, metadata from checkpoints").fetchall()
    rows += run.conn.execute("select value, channel from writes").fetchall()
    blob = b"".join(x if isinstance(x, bytes) else str(x).encode() for r in rows for x in r)
    assert b"<PERSON>" in blob
    assert b"John Doe" not in blob and "John Doe" not in dump


# --- Milestone 3: rewriting, reranking, thresholds, hallucination checks ---

def prompt(run, schema):
    return next(human for s, _, human in reversed(run.prompts) if s is schema)


def earlier(text, reply, minutes=5, mid="OLD", **fields):
    functions.insert_message(Message(
        message_id=mid, patient_id="P001", text=text, final_response=reply,
        status=MessageStatus.AUTO_SENT, created_at=utcnow() - timedelta(minutes=minutes), **fields))


def test_follow_up_question_is_searched_as_a_full_question(run):
    earlier("I am John Doe. When are you open?", "9 to 5 on weekdays.")
    earlier("old news", "from last week", minutes=60 * 24 * 7, mid="ANCIENT")
    m = run(result("CLINIC_INFORMATION", query="Is the clinic open on Sundays?"), text="And on Sundays?")
    seen = prompt(run, IntentRiskResult)
    assert "Patient: I am <PERSON>. When are you open?\nClinic: 9 to 5 on weekdays." in seen
    assert "last week" not in seen
    assert run.queries == [["And on Sundays?", "Is the clinic open on Sundays?"]]
    assert "Is the clinic open on Sundays?" in prompt(run, DraftResult)
    assert m.search_query == "Is the clinic open on Sundays?"


def test_first_message_has_no_conversation(run):
    run(result("CLINIC_INFORMATION"))
    assert "Earlier conversation" not in prompt(run, IntentRiskResult)


def test_changing_the_time_keeps_the_doctor_named_before(run):
    earlier("I want Dr. Rao on Monday at 10 AM", "This time is open.")
    m = run(result("SCHEDULING"), text="make it 3 PM instead", replies=request("BOOK", at="15:00", doctor="D003"))
    assert [o.doctor_id for o in m.proposal.options] == ["D003"]
    # The clinic's own words don't count as the patient naming a doctor.
    m = run(result("SCHEDULING"), text="ok", replies=request("BOOK", doctor="D005"))
    assert "D005" not in [o.doctor_id for o in m.proposal.options]


# --- asking which department or doctor, and building on the answer ---

MON = clinic._today() + timedelta(days=7)  # 10 AM is worked every day of the year


def ask_first(run, text="I want an appointment", **wish):
    m = run(result("SCHEDULING"), text=text, replies=request("BOOK", **wish))
    assert m.proposal is None and "Dermatology" in m.appointment_request.choices
    return m


def test_plain_request_is_asked_even_if_the_model_guesses(run):
    m = run(result("SCHEDULING", department="dermatology"), text="I want an appointment tomorrow at 10",
            replies=request("BOOK", doctor="D003"))
    assert m.status == MessageStatus.AUTO_SENT and m.proposal is None
    # but what the patient says about their need still counts
    m = run(result("SCHEDULING", department="pediatrics"), text="an appointment for my toddler", replies=request("BOOK"))
    assert {o.doctor_id for o in m.proposal.options} == {"D007", "D008"}


@pytest.mark.parametrize("answer,doctors", [
    ("Dermatology", {"D003", "D004"}), ("dermatolgy please", {"D003", "D004"}),
    ("I'd like to see Dr. Rao", {"D003"}), ("not sure", {"D001", "D002"}),
    ("General Medicine", {"D001", "D002"}),
])
def test_a_short_answer_needs_no_model_and_keeps_the_time(run, answer, doctors):
    ask_first(run, day=MON.isoformat(), at="10:00")
    run.prompts.clear()
    m = run(boom, text=answer)
    assert run.prompts == [] and m.status == MessageStatus.AUTO_SENT
    assert {o.doctor_id for o in m.proposal.options} == doctors
    start = m.proposal.options[0].start.astimezone(llm.get_settings().tz)
    assert (start.date(), start.hour) == (MON, 10)


def test_a_longer_answer_is_read_by_the_model_and_keeps_the_day(run):
    ask_first(run, day=MON.isoformat())
    m = run(result("SCHEDULING"), text="appointment with the skin doctor, 10 AM", replies=request("BOOK", at="10:00"))
    assert (m.appointment_request.date, m.appointment_request.time) == (MON.isoformat(), "10:00")
    assert {o.doctor_id for o in m.proposal.options} == {"D003", "D004"}
    m = run(result("SCHEDULING"), text="make it 9 AM instead", replies=request("RESCHEDULE", at="09:00"))
    assert (m.proposal.action, m.appointment_request.time) == ("BOOK", "09:00")  # still the new booking
    assert {o.doctor_id for o in m.proposal.options} == {"D003", "D004"}


def test_a_new_request_starts_again(run):
    m = ask_first(run)
    m = run(boom, text="Dr. Rao")
    clinic.answer_proposal(m.message_id, "P001", True)
    ask_first(run)                                 # booked: the next one is a new request
    ask_first(run, "I want an appointment on Friday", doctor="D003")


@pytest.mark.parametrize("text", ["Dermatology", "not sure"])
def test_the_same_words_without_a_question_go_to_the_model(run, text):
    run(result("CLINIC_INFORMATION"), text=text)
    assert IntentRiskResult in [s for s, _, _ in run.prompts]


def test_symptoms_in_the_answer_still_reach_a_doctor(run):
    ask_first(run)
    m = run(result("SYMPTOM_ESCALATION", "MEDIUM"), text="Dermatology, I have a rash")
    assert m.status == MessageStatus.HITL_PENDING


def test_cancelling_does_not_continue_the_booking(run):
    ask_first(run)
    m = run(result("CANCELLATION"), text="forget it, cancel", replies=request("CANCEL"))
    assert "couldn't find an upcoming appointment" in m.final_response and m.appointment_request is None


def test_only_relevant_passages_reach_the_reply_and_citations_are_real(run):
    m = run(result("CLINIC_INFORMATION"))
    context = prompt(run, DraftResult)
    assert "Open 9 to 5" in context and "No smoking" not in context
    assert "Today is " in context
    assert m.source_citations == ["Visiting"]


@pytest.mark.parametrize("chosen,titles", [
    ([2, 1, 2, 99, 0], ["Policies", "Clinic Timings"]),  # reordered; repeats and invalid ones dropped
    ([], []),
])
def test_rerank_checks_the_models_numbers(monkeypatch, chosen, titles):
    monkeypatch.setattr(rag_pipeline, "invoke_structured", lambda *a: RerankResult(relevant_passages=chosen))
    passages = [rag_pipeline.Passage(title=t, text=t) for t in ("Clinic Timings", "Policies", "Other")]
    assert [p.title for p in rag_pipeline.rerank("q", passages)] == titles


def test_failed_rerank_keeps_the_search_order(run):
    m = run(result("CLINIC_INFORMATION"), replies={RerankResult: ConnectionError("down")})
    assert m.status == MessageStatus.AUTO_SENT and "No smoking" in prompt(run, DraftResult)


def test_live_timings_and_doctors_survive_a_failed_rerank(run, monkeypatch):
    """Regression: many search results pushed the live records out of the reply."""
    monkeypatch.setattr(rag_pipeline, "search", lambda q: [
        Document(page_content=f"Topic {i}", metadata={"title": f"T{i}"}) for i in range(8)])
    run(result("CLINIC_INFORMATION"), replies={RerankResult: ConnectionError("down")})
    context = prompt(run, DraftResult)
    assert "Current timings" in context and "Dr. Neha Kapoor" in context and "Topic 0" in context


def test_reranking_can_be_turned_off(run, settings, monkeypatch):
    monkeypatch.setattr(settings, "rerank_enabled", False)
    assert run(result("CLINIC_INFORMATION")).status == MessageStatus.AUTO_SENT
    assert RerankResult not in [s for s, _, _ in run.prompts]


@pytest.mark.parametrize("replies", [
    {RerankResult: RerankResult(relevant_passages=[])},
    {DraftResult: DraftResult(clinical_reasoning="c", answered=False, source_citations=[],
                              draft_response="I don't know. The clinic will follow up.")},
])
def test_unanswered_question_reaches_a_person(run, replies):
    """The reply promises a follow-up. In Milestone 2 nobody was told."""
    m = run(result("CLINIC_INFORMATION"), text="Is there parking?", replies=replies)
    assert m.status == MessageStatus.HITL_PENDING and "doesn't answer" in m.hitl_reason
    assert m.draft_response


def test_clinical_words_stop_a_model_written_reply_but_not_a_fixed_one(run):
    m = run(result("GENERAL_QUERY"), text="ok, still have a fever though")
    assert m.status == MessageStatus.HITL_PENDING and "symptom or medicine" in m.hitl_reason
    m = run(result("SCHEDULING"), text="see a skin doctor about my allergy test", replies=request("BOOK"))
    assert m.status == MessageStatus.AUTO_SENT


def test_invented_details_are_caught_without_the_model(run):
    m = run(result("CLINIC_INFORMATION"), replies={DraftResult: DraftResult(
        clinical_reasoning="c", answered=True, draft_response="We close at 8 PM.", source_citations=[])})
    assert m.status == MessageStatus.HITL_PENDING
    assert m.validation.unsupported_claims == ['"8 PM" is not in the clinic information.']
    assert ValidationResult not in [s for s, _, _ in run.prompts]


CONTEXT = "Open 9:00 AM to 5:00 PM, call 011-2345 or a@clinic.in. Dr. Kavya Rao, 1 hour each."


@pytest.mark.parametrize("draft,problems", [
    ("We're open 9 a.m. to 5 p.m.", 0), ("Open 9 to 5.", 0), ("Open 09:00-17:00", 0),
    ("Dr. Rao will see you for 1 hour.", 0), ("1. Send a message\n2. Confirm it", 0),
    ("Mail a@clinic.in.", 0), ("We close at 9 PM.", 1), ("It costs 500.", 1), ("Dr. Patel is in.", 1),
    ("Dr. Anil Rao is in.", 1), ("Mail b@clinic.in", 1), ("Dear <PERSON>", 1),
])
def test_unsupported_facts(draft, problems):
    assert len(llm.unsupported_facts(draft, CONTEXT)) == problems


def test_the_model_client_is_reused():
    """Regression: building one per call added about 5 seconds to every message."""
    assert llm.get_chat_model(0.0) is llm.get_chat_model(0.0)
    assert llm.get_chat_model(0.3).temperature == 0.3


MONDAY = date(2026, 12, 28)


@pytest.mark.parametrize("text,model_said,day", [
    ("I want to book an appointment on friday at 1PM", date(2027, 1, 8), date(2027, 1, 1)),   # reported by the user
    ("Is Dr. Mehta free on Thursday?", date(2027, 1, 7), date(2026, 12, 31)),
    ("friday pls", date(2027, 1, 1), date(2027, 1, 1)), ("fri at 1.30", date(2027, 1, 8), date(2027, 1, 1)),
    ("next Friday", date(2027, 1, 1), date(2027, 1, 8)),
    ("on Monday", date(2027, 1, 11), date(2027, 1, 4)), ("today, Monday", MONDAY, MONDAY),
    # Said more exactly, or not at all: the model's date stands.
    ("Friday the 8th", date(2027, 1, 8), date(2027, 1, 8)), ("Friday 8 Jan", date(2027, 1, 8), date(2027, 1, 8)),
    ("Friday in two weeks", date(2027, 1, 8), date(2027, 1, 8)), ("make it 3 PM", date(2027, 1, 8), date(2027, 1, 8)),
    ("any day except Friday", None, None),
])
def test_code_decides_which_week_is_meant(text, model_said, day):
    assert llm.right_week(model_said, text, MONDAY) == day


@pytest.mark.parametrize("draft,invented", [
    ("Yes, there is free parking behind the building.", True), ("We accept all major insurance plans.", True),
    ("You can pay the fee at reception.", True), ("We don't offer home visits.", True),
    ("I don't have information about parking. The clinic will follow up with you.", False),
    ("We are open on Monday.", False),
])
def test_invented_services_are_caught_without_the_model(monkeypatch, draft, invented):
    monkeypatch.setattr(llm, "invoke_structured", lambda *a: ValidationResult(grounded=True))
    question = "Is there parking? Do you take insurance, what is the fee, and do you do home visits?"
    assert llm.validate_response(draft, ["Open on Monday."], patient_message=question).grounded is not invented
    assert llm.validate_response(draft, ["Open on Monday.", question]).grounded  # now the clinic says it


def test_review_rules_and_the_right_week_apply_to_real_messages(run):
    """The whole pipeline: a model that picks the later Friday, and a clinic that checks bookings."""
    clinic.save_review_rules(clinic.ReviewRules(review_intents=["SCHEDULING"]))
    today = utcnow().astimezone(llm.get_settings().tz).date()
    friday = today + timedelta(days=(4 - today.weekday()) % 7 or 7)
    m = run(result("SCHEDULING"), text="a skin doctor on friday at 10 please",
            replies=request("BOOK", (friday + timedelta(days=7)).isoformat(), "10:00"))
    assert m.appointment_request.date == friday.isoformat()
    assert m.status == MessageStatus.HITL_PENDING and "review rules" in m.hitl_reason
    assert run(result("CLINIC_INFORMATION")).status == MessageStatus.AUTO_SENT


A_FILE = {"file_id": "F1", "name": "John Doe scan.pdf", "content_type": "application/pdf", "size": 5}


def test_a_message_with_a_file_always_goes_to_a_doctor(run):
    m = run(result("CLINIC_INFORMATION"), attachments=[A_FILE])
    assert m.status == MessageStatus.HITL_PENDING and "attached a file" in m.hitl_reason
    assert m.draft_response == "We open at 9." and m.final_response is None
    m = run(result("SCHEDULING"), text="dr rao please", replies=request("BOOK"), attachments=[A_FILE])
    assert m.status == MessageStatus.HITL_PENDING and m.proposal


def test_a_file_alone_goes_to_the_doctor_who_has_the_conversation(run):
    before = run(result("PRESCRIPTION_REFILL", department="dermatology"), text="renew my cream")
    run.prompts.clear()
    m = run(boom, text="", attachments=[A_FILE])
    assert run.prompts == [] and m.status == MessageStatus.HITL_PENDING and "only a file" in m.hitl_reason
    assert m.assigned_doctor_id == before.assigned_doctor_id and m.department_id == "dermatology"
    assert clinic.priority_of(m) == "SOON" and m.draft_response is None


def test_a_file_alone_from_a_new_patient_still_reaches_a_doctor(run):
    m = run(boom, text="", attachments=[A_FILE])
    assert m.status == MessageStatus.HITL_PENDING and m.assigned_doctor_id


def test_the_model_hears_about_an_earlier_file_but_not_its_name(run):
    run(boom, text="", attachments=[A_FILE])
    run(result("CLINIC_INFORMATION"), text="are you open on Sunday?")
    everything = " ".join(h for _, _, h in run.prompts)
    assert "(sent a file)" in everything and "scan" not in everything
