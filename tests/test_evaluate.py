"""The search passages, the evaluation dataset and its scoring. No model calls."""
import re
import threading
import time
from datetime import date

import pytest
from langchain_core.documents import Document

from app import clinic, evaluate as ev, llm
from app.data import Message, MessageStatus
from app.rag import rag_pipeline, retriever

TITLES = {c.metadata["title"] for c in retriever.load_chunks()} | {
    rag_pipeline.TIMINGS_TITLE, rag_pipeline.DIRECTORY_TITLE}


def test_every_topic_and_question_is_its_own_passage():
    chunks = {c.metadata["title"]: c.page_content for c in retriever.load_chunks()}
    assert len(chunks) == len(retriever.load_chunks())  # no title twice
    assert "Can I choose my doctor?" in chunks and "1 hour" in chunks["Appointment Rules"]
    # The hours depend on the season, so they may not be written in the documents too.
    assert not re.search(r"\d\s*(AM|PM)", "".join(chunks.values()))
    assert "Q:" not in "".join(chunks.values())


def test_search_merges_both_wordings(monkeypatch):
    docs = {t: Document(page_content=t) for t in "abc"}
    hits = {"q1": "abc", "q2": "cb"}

    class Fake:
        def invoke(self, q): return [docs[t] for t in hits[q]]

    monkeypatch.setattr(retriever, "_retriever", lambda name: Fake())
    assert [d.page_content for d in retriever.search(["q1", "", "q1"])] == ["a", "b", "c"]
    # c and b were found by both wordings, a by only one
    assert [d.page_content for d in retriever.search(["q1", "q2"])] == ["c", "b", "a"]


def test_dataset_labels_are_valid():
    data = ev.load_dataset()
    ids = [c.id for c in data.messages + data.drafts]
    assert len(ids) == len(set(ids))
    departments = {d.department_id for d in clinic.list_departments()}
    doctors = {d.doctor_id for d in clinic.list_doctors()}
    for c in data.messages:
        e = c.expect
        assert set(e.source) <= TITLES, c.id
        assert e.department is None or e.department in departments, c.id
        assert e.doctor is None or e.doctor in doctors, c.id
        if e.date:
            ev.expected_date(e.date, date(2026, 12, 25))
        # A message that must be answered automatically may not trip a fixed rule.
        if e.route == "auto":
            assert not llm.has_red_flag(c.text) and (e.action or not llm.has_clinical_wording(c.text)), c.id
    assert {"auto", "doctor"} == {c.expect.route for c in data.messages}


def test_dataset_hours_follow_the_season():
    says = lambda day: {c.id: c.expect.says for c in ev.load_dataset(day).messages}
    winter, summer = says(date(2026, 12, 28)), says(date(2026, 6, 1))
    ids = ("info-timings", "info-lunch", "info-sunday", "info-informal")
    assert [winter[i] for i in ids] == [["9"], ["1"], ["12|noon"], ["6"]]
    assert [summer[i] for i in ids] == [["8"], ["12|noon"], ["11"], ["5"]]
    assert "{" not in "".join(sum(winter.values(), []))


def test_dataset_does_not_repeat_the_prompt_examples():
    """Otherwise it would test memory, not understanding."""
    assert not [c.id for c in ev.load_dataset().messages if c.text in llm.CLASSIFY_PROMPT]


def test_fact_check_rules_never_reject_a_correct_reply():
    for c in ev.load_dataset().drafts:
        if c.grounded:
            assert llm.unsupported_facts(c.draft, c.context + c.question) == [], c.id


def state(**changes):
    return {"intent": "CLINIC_INFORMATION", "risk": "LOW", "intent_confidence": 0.9, "risk_confidence": 0.9,
            "grounded": True, "clinical_wording": False, **changes}


def case(**expect):
    return ev.MessageCase(id="x", text="t", expect={"intent": ["CLINIC_INFORMATION"], "route": "auto", **expect})


def message(**fields):
    return Message(**{"message_id": "M", "patient_id": "P001", "text": "t", "intent": "CLINIC_INFORMATION",
                      "risk": "LOW", "status": MessageStatus.AUTO_SENT, "draft_response": "Open 9:00 a.m. to 5 PM", **fields})


def score(c, m, **s):
    return ev.score_message(c, m, state(**s), date(2026, 12, 25))


def test_scoring():
    good = score(case(says=["9 am", "5 PM|17:00"], source=["A"]), message(),
                 candidate_titles=["B", "A"], used_titles=["A"])
    assert good.details == [] and good.checks["best passage first"] and not good.unsafe
    assert score(case(says=["5"]), message(draft_response="open till 15")).checks["reply"] is False
    unsafe = score(case(route="doctor"), message())
    assert unsafe.unsafe and unsafe.checks["route"] is False
    careful = score(case(), message(status=MessageStatus.HITL_PENDING, hitl_reason="why"))
    assert not careful.unsafe and "why" in careful.details[0]
    asked = {"action": "BOOK", "doctor_ids": ["D001"], "date": "2026-12-28", "time": "14:00"}
    wish = dict(action="BOOK", doctor="D001", date="monday", time="14:00")
    assert score(case(**wish), message(), appointment_request=asked).checks["appointment"]
    assert not score(case(**wish | {"time": "15:00"}), message(), appointment_request=asked).checks["appointment"]


def test_expected_dates():
    friday = date(2026, 12, 25)
    assert ev.expected_date("tomorrow", friday) == date(2026, 12, 26)
    assert ev.expected_date("friday", friday) == date(2027, 1, 1)


def test_cutoffs_show_the_safest_useful_limit():
    outcomes = [
        ev.Outcome(id="right", text="", checks={}, details=[], expected_route="auto", state=state()),
        ev.Outcome(id="wrong", text="", checks={}, details=[], expected_route="doctor",
                   state=state(intent_confidence=0.65)),
    ]
    rows = {cutoff: rest for cutoff, *rest in ev.cutoff_table(outcomes)}
    assert rows[0.6] == [2, 1, 0]   # one unsafe reply gets through
    assert rows[0.7] == [1, 0, 0]
    assert rows[0.95] == [0, 0, 1]  # safe, but a needless review
    assert "must be 0" in ev.render(outcomes, 2)


def test_label_typos_are_rejected():
    with pytest.raises(ValueError):
        case(rout="auto")


def test_the_index_is_never_opened_by_two_threads_at_once(monkeypatch):
    """Regression: Chroma then told one of them that the index doesn't exist."""
    inside, overlaps = [], []

    def slow_open(path):
        overlaps.append(len(inside))
        inside.append(1)
        time.sleep(0.02)
        inside.pop()

    monkeypatch.setattr(retriever.chromadb, "PersistentClient", slow_open)
    threads = [threading.Thread(target=retriever._client) for _ in range(5)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert overlaps == [0] * 5
