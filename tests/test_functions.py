from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from pymongo.errors import DuplicateKeyError

from app import functions as f
from app import seed
from app.data import (
    Appointment, AppointmentAction, Message, MessageStatus, ProposalStatus, RiskLevel, utcnow,
)

IST = ZoneInfo("Asia/Kolkata")
MONDAY, SUNDAY = date(2026, 9, 7), date(2026, 9, 6)


def ist(day, hour, minute=0):
    return datetime.combine(day, time(hour, minute), tzinfo=IST)


def book(start, patient="P001", appt_id=None):
    a = Appointment(appointment_id=appt_id or f.new_appointment_id(), patient_id=patient,
                    doctor_id="D001", start=start, end=start + timedelta(hours=1))
    f.insert_appointment(a)
    return a


def offer(action, patient="P001", when=None, status=MessageStatus.AUTO_SENT):
    """A stored message carrying a real offer; returns its id."""
    text, proposal = f.propose_appointment_change(patient, action, when and when.date(), when and when.time())
    m = Message(message_id=f.new_message_id(), patient_id=patient, text="x",
                status=status, proposal=proposal)
    f.insert_message(m)
    return m.message_id


def future(days=3, hour=10):
    day = datetime.now(IST).date() + timedelta(days=days)
    if day.weekday() == 6:
        day += timedelta(days=1)
    return ist(day, hour)


# --- slot rules ---

def test_weekday_slots_exclude_lunch():
    assert [s.hour for s, _ in f.slots_for_day(MONDAY)] == [9, 10, 11, 13, 14, 15, 16]


def test_sunday_has_two_slots():
    assert [s.hour for s, _ in f.slots_for_day(SUNDAY)] == [9, 10]


def test_first_available_skips_booked_and_cancelled_frees_the_slot(db):
    a = book(ist(MONDAY, 9))
    assert f.find_first_available_slot("D001", ist(MONDAY, 8))[0] == ist(MONDAY, 10)
    db["appointments"].update_one({"appointment_id": a.appointment_id}, {"$set": {"status": "CANCELLED"}})
    assert f.find_first_available_slot("D001", ist(MONDAY, 8))[0] == ist(MONDAY, 9)


def test_slots_use_clinic_time_not_utc():
    """Regression: at 3 PM in India the first version offered 10 AM the same day."""
    now = datetime(2026, 9, 7, 9, 30, tzinfo=timezone.utc)  # 15:00 IST
    assert f.find_first_available_slot("D001", now)[0] == ist(MONDAY, 15)
    after = now + timedelta(minutes=1)
    assert f.find_first_available_slot("D001", after)[0] == ist(MONDAY, 16)


@pytest.mark.parametrize("days", [1, 14, 60])
def test_one_query_however_long_the_search(monkeypatch, days):
    calls = []
    monkeypatch.setattr(f, "get_appointments_for_doctor_range", lambda *a: calls.append(a) or [])
    f.find_first_available_slot("D001", ist(MONDAY, 9), search_days=days)
    assert len(calls) == 1


def test_choose_slot():
    now = ist(MONDAY, 8)
    tuesday = MONDAY + timedelta(days=1)
    pick = lambda d=None, t=None: f.choose_slot("D001", d, t, now=now)
    assert pick()[0][0] == ist(MONDAY, 9) and pick()[1] is True
    assert pick(tuesday, time(14)) == ((ist(tuesday, 14), ist(tuesday, 15)), True)
    assert pick(tuesday)[0][0] == ist(tuesday, 9)
    slot, exact = pick(tuesday, time(12))           # lunch -> next opening after it
    assert (slot[0], exact) == (ist(tuesday, 13), False)
    slot, exact = pick(tuesday, time(20))           # closed -> next morning
    assert (slot[0], exact) == (ist(tuesday + timedelta(days=1), 9), False)
    slot, exact = pick(MONDAY - timedelta(days=30))  # past date -> never "as requested"
    assert slot[0] >= now and exact is False
    book(ist(tuesday, 14))
    slot, exact = pick(tuesday, time(14))
    assert (slot[0], exact) == (ist(tuesday, 15), False)


def test_llm_dates_and_times_are_parsed_defensively():
    assert f.parse_date("2026-09-07") == MONDAY
    assert f.parse_time("14:00") == time(14) and f.parse_time("9:30") == time(9, 30)
    for bad in (None, "", "tomorrow", "2026-13-40", "25:00", "2 PM"):
        assert f.parse_date(bad) is None and f.parse_time(bad) is None


# --- appointments: queries, offers, changes ---

def test_past_appointments_are_not_upcoming():
    book(datetime(2025, 1, 1, 9, tzinfo=timezone.utc))
    assert f.get_upcoming_appointments("P001") == []


def test_database_blocks_double_booking():
    book(future())
    with pytest.raises(DuplicateKeyError):
        book(future(), patient="P002")


def test_nothing_is_booked_until_confirmed(db):
    mid = offer(AppointmentAction.BOOK, when=future())
    assert db["appointments"].count_documents({}) == 0
    result = f.answer_proposal(mid, "P001", accept=True)
    assert result.proposal.status == ProposalStatus.CONFIRMED
    assert "Booked" in result.proposal.outcome
    assert f.get_upcoming_appointments("P001")[0].start == future()


def test_confirming_twice_books_once(db):
    mid = offer(AppointmentAction.BOOK, when=future())
    f.answer_proposal(mid, "P001", accept=True)
    assert f.answer_proposal(mid, "P001", accept=True) is None
    assert db["appointments"].count_documents({}) == 1


def test_two_patients_offered_the_same_slot_only_first_gets_it():
    first, second = offer(AppointmentAction.BOOK, when=future()), offer(AppointmentAction.BOOK, "P002", future())
    assert f.answer_proposal(first, "P001", True).proposal.status == ProposalStatus.CONFIRMED
    late = f.answer_proposal(second, "P002", True).proposal
    assert late.status == ProposalStatus.FAILED and "just taken" in late.outcome


def test_cancel_and_reschedule_really_change_the_appointment():
    a = book(future())
    f.answer_proposal(offer(AppointmentAction.RESCHEDULE, when=future(hour=15)), "P001", True)
    assert f.get_appointment(a.appointment_id).start == future(hour=15)
    f.answer_proposal(offer(AppointmentAction.CANCEL), "P001", True)
    assert f.get_appointment(a.appointment_id).status == "CANCELLED"


def test_stale_offer_does_not_change_a_moved_appointment():
    a = book(future())
    old_offer = offer(AppointmentAction.CANCEL)
    f.answer_proposal(offer(AppointmentAction.RESCHEDULE, when=future(hour=15)), "P001", True)
    assert f.answer_proposal(old_offer, "P001", True).proposal.status == ProposalStatus.FAILED
    assert f.get_appointment(a.appointment_id).status == "BOOKED"


def test_offer_cannot_be_used_by_another_patient_or_before_approval():
    assert f.answer_proposal(offer(AppointmentAction.BOOK), "P002", True) is None
    waiting = offer(AppointmentAction.BOOK, status=MessageStatus.HITL_PENDING)
    assert f.answer_proposal(waiting, "P001", True) is None


def test_declining_changes_nothing(db):
    result = f.answer_proposal(offer(AppointmentAction.BOOK), "P001", accept=False)
    assert result.proposal.status == ProposalStatus.DECLINED
    assert db["appointments"].count_documents({}) == 0


def test_cancel_picks_the_appointment_on_the_named_date():
    book(future(3)), book(future(8))
    _, p = f.propose_appointment_change("P001", AppointmentAction.CANCEL, future(8).date())
    assert p.current_start == future(8)


def test_replies_without_an_offer():
    text, p = f.propose_appointment_change("P001", AppointmentAction.CANCEL)
    assert p is None and "couldn't find" in text
    text, p = f.propose_appointment_change("P001", AppointmentAction.VIEW)
    assert p is None and "no upcoming" in text


# --- messages ---

def test_status_and_history_change_together():
    f.insert_message(Message(message_id="M1", patient_id="P001", text="x"))
    f.update_message("M1", {}, new_status=MessageStatus.HITL_PENDING)
    m = f.get_message("M1")
    assert m.status == MessageStatus.HITL_PENDING
    assert [e.status for e in m.status_history] == ["PENDING", "HITL_PENDING"]


def test_interrupted_messages_go_to_the_doctor_and_finished_ones_do_not():
    f.insert_message(Message(message_id="M1", patient_id="P001", text="x"))
    f.insert_message(Message(message_id="M2", patient_id="P001", text="x", status=MessageStatus.AUTO_SENT))
    assert f.recover_interrupted_messages() == 1
    assert f.get_message("M1").status == MessageStatus.HITL_PENDING
    assert f.get_message("M2").status == MessageStatus.AUTO_SENT


def test_queue_is_most_urgent_then_oldest():
    base = utcnow()
    make = lambda i, risk, age: Message(message_id=i, patient_id="P001", text="x", risk=risk,
                                        created_at=base - timedelta(hours=age))
    msgs = [make("low", RiskLevel.LOW, 9), make("high", RiskLevel.HIGH, 1),
            make("med", RiskLevel.MEDIUM, 5), make("crashed", None, 2)]
    assert [m.message_id for m in sorted(msgs, key=f.queue_order)] == ["crashed", "high", "med", "low"]


def test_seeding_twice_adds_nothing(db):
    seed.seed()
    seed.seed()
    assert db["appointments"].count_documents({}) == 1
    assert db["patients"].count_documents({}) == 3
