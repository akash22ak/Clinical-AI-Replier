"""Doctors, schedules, routing, availability and appointments."""
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError

from app import clinic as c
from app import functions as f
from app import seed
from app.clinic import AppointmentWish
from app.data import (
    Appointment, AppointmentAction as Act, AppointmentEvent, DepartmentIn, DoctorIn, Message,
    AssignIn, DoctorRespondIn, EscalateIn, MessageStatus, Priority, ProposalStatus, RejectIn, ReviewRules, TimeOffIn,
    utcnow,
)

IST = ZoneInfo("Asia/Kolkata")
MONDAY, SUNDAY = date(2026, 9, 7), date(2026, 9, 6)


def ist(day, hour, minute=0):
    return datetime.combine(day, time(hour, minute), tzinfo=IST)


def future(weekday=0, hour=10):
    """That weekday at least three days from now, so tests never depend on today."""
    day = datetime.now(IST).date() + timedelta(days=3)
    return ist(day + timedelta(days=(weekday - day.weekday()) % 7), hour)


def book(start, doctor="D001", patient="P001"):
    a = Appointment(appointment_id=f.new_appointment_id(), patient_id=patient, doctor_id=doctor,
                    start=start, end=start + timedelta(hours=1))
    c.insert_appointment(a)
    return a


def propose(action, patient="P001", doctors=(), when=None, mentioned=None, **wish):
    return c.propose_appointment_change(patient, AppointmentWish(
        action=action, doctor_ids=list(doctors), mentioned_ids=list(mentioned or doctors),
        wanted_date=when and when.date(), wanted_time=when and when.time(), **wish))[:2]


def offer(action, patient="P001", status=MessageStatus.AUTO_SENT, **wish):
    """A stored message carrying a real offer; returns its id."""
    if action == Act.BOOK and not wish:
        wish = {"department_id": "general-medicine"}
    text, proposal = propose(action, patient, **wish)
    m = Message(message_id=f.new_message_id(), patient_id=patient, text="x", status=status,
                proposal=proposal, final_response=text)
    f.insert_message(m)
    return m.message_id


# --- schedules ---------------------------------------------------------------

SUMMER_DAY, WINTER_DAY = [8, 9, 10, 11, 13, 14, 15, 16], [9, 10, 11, 12, 14, 15, 16, 17]


@pytest.mark.parametrize("day,hours", [
    (date(2026, 9, 30), SUMMER_DAY), (date(2026, 10, 1), WINTER_DAY),   # the last and first days of each
    (date(2027, 3, 31), WINTER_DAY), (date(2027, 4, 1), SUMMER_DAY),
    (date(2026, 9, 27), [9, 10]), (date(2026, 10, 4), [10, 11]),        # Sundays
])
def test_hours_follow_the_season_every_year_for_every_doctor(day, hours):
    for d in c.list_doctors():
        assert [s.hour for s, _ in c.slots_for_day(d, day)] == hours


def test_a_search_across_the_season_change_uses_each_days_own_hours():
    slots = c.free_slots([c.get_doctor("D001")], ist(date(2026, 9, 30), 16), search_days=2)["D001"]
    assert [s.hour for s, _ in slots] == [16, *WINTER_DAY]


def test_timings_text_marks_the_current_season():
    winter, summer = c.clinic_timings(date(2026, 12, 28)).split("\n"), c.clinic_timings(date(2026, 6, 1)).split("\n")
    assert winter[0] == ("Current timings (winter, October to March): Monday-Saturday 9 AM-1 PM, 2 PM-6 PM; "
                         "Sunday 10 AM-12 PM. Lunch break 1 PM-2 PM, not on Sunday.")
    assert summer[0] == ("Current timings (summer, April to September): Monday-Saturday 8 AM-12 PM, 1 PM-5 PM; "
                         "Sunday 9 AM-11 AM. Lunch break 12 PM-1 PM, not on Sunday.")
    assert winter[1].startswith("Not current.") and summer[1].startswith("Not current.")


def test_doctors_saved_with_their_own_hours_now_work_the_clinic_hours(db):
    """Milestone 2 stored weekly hours per doctor."""
    db["doctors"].update_one({"doctor_id": "D005"}, {"$set": {
        "schedule": {"hours": [{"weekday": 0, "start": 9, "end": 12}]}}})
    assert len(c.slots_for_day(c.get_doctor("D005"), MONDAY)) == 8


def test_leave_must_end_after_it_starts():
    with pytest.raises(ValidationError):
        TimeOffIn(start_date=date(2026, 9, 8), end_date=date(2026, 9, 7))


def test_leave_flags_bookings_but_keeps_them():
    a = book(future())
    assert [x.conflict for x in c.get_doctor_appointments("D001")] == [False]
    d = c.add_time_off("D001", TimeOffIn(start_date=future().date(), end_date=future().date()))
    assert c.slots_for_day(d, future().date()) == []
    assert [x.conflict for x in c.get_doctor_appointments("D001")] == [True]
    assert c.get_appointment(a.appointment_id).status == "BOOKED"
    c.delete_time_off("D001", d.time_off[0].time_off_id)
    assert [x.conflict for x in c.get_doctor_appointments("D001")] == [False]
    book(future(hour=19), "D002")  # booked when the hours were different
    assert [x.conflict for x in c.get_doctor_appointments("D002")] == [True]


def test_directory_shows_leave_dates_but_not_the_reason():
    c.add_time_off("D003", TimeOffIn(start_date=future().date(), end_date=future().date(), reason="surgery"))
    text = c.clinic_directory()
    assert f"On leave {future().date()}" in text and "surgery" not in text


def test_past_leave_and_unknown_ids_are_refused():
    with pytest.raises(c.ClinicRuleError):
        c.add_time_off("D001", TimeOffIn(start_date=date(2020, 1, 1), end_date=date(2020, 1, 2)))
    for call in (lambda: c.get_doctor("D999"), lambda: c.delete_time_off("D001", "nope")):
        with pytest.raises(c.NotFoundError):
            call()


# --- doctors and departments -------------------------------------------------

def test_add_department_and_doctor():
    dep = c.add_department(DepartmentIn(name="Eye Care", keywords=["eye", "vision"]))
    assert dep.department_id == "eye-care" and dep.is_default is False
    d = c.add_doctor(DoctorIn(name="dr asha Menon", department_id="eye-care"))
    assert (d.doctor_id, d.name) == ("D009", "Dr. asha Menon")
    assert c.match_department("my eyes hurt", c.list_departments()) == "eye-care"
    assert "Dr. asha Menon" in c.clinic_directory()
    for bad in (lambda: c.add_department(DepartmentIn(name="eye care")),
                lambda: c.add_doctor(DoctorIn(name="Dr. Asha Menon", department_id="eye-care")),
                lambda: c.add_doctor(DoctorIn(name="Dr.", department_id="eye-care"))):
        with pytest.raises(c.ClinicRuleError):
            bad()
    with pytest.raises(c.NotFoundError):
        c.add_doctor(DoctorIn(name="X Y", department_id="nope"))


def test_deactivating_hands_over_waiting_messages(db):
    f.insert_message(Message(message_id="M1", patient_id="P001", text="x", risk="MEDIUM",
                             status=MessageStatus.HITL_PENDING, assigned_doctor_id="D003"))
    c.set_doctor_active("D003", False)
    assert f.get_message("M1").assigned_doctor_id == "D004"  # same department
    assert "D003" not in [d.doctor_id for d in c.public_doctors()]
    db["doctors"].update_many({"doctor_id": {"$ne": "D001"}}, {"$set": {"active": False}})
    with pytest.raises(c.ClinicRuleError):
        c.set_doctor_active("D001", False)


@pytest.mark.parametrize("text,expected", [
    ("I need a skin doctor", "dermatology"), ("my knees hurt", "orthopedics"),
    ("appointment for my daughter", "pediatrics"), ("a general physician please", "general-medicine"),
    ("I want an appointment", None), ("my child has a rash", None),  # two fit: ask the LLM
    ("I will come early", None),
])
def test_department_from_everyday_words(text, expected):
    assert c.match_department(text, c.list_departments()) == expected


def test_llm_department_is_checked():
    assert c.resolve_department(None, " Dermatology ") == "dermatology"
    assert c.resolve_department(None, "cardiology") is None
    assert c.resolve_department(None, "general-medicine") is None  # "nothing in particular"
    assert c.resolve_department("general-medicine", "dermatology") == "general-medicine"


# --- which doctor was named --------------------------------------------------

@pytest.mark.parametrize("text,ids,unknown", [
    ("I want Dr. Sharma tomorrow at 2 PM", ["D001"], False),
    ("book dr rao", ["D003"], False), ("Dr.Rao please", ["D003"], False),
    ("doctor mehta's slot", ["D004"], False), ("is Kavya Rao free?", ["D003"], False),
    ("Dr Kavya tomorrow", ["D003"], False), ("Dr. Kavya Tomorrow", ["D003"], False),
    ("Rao madam", ["D003"], False), ("Dr. Sharmaa", ["D001"], False),
    ("Dr Anil Sharmaa", ["D001"], False),
    ("move me from Dr. Rao to Dr. Mehta", ["D003", "D004"], False),
    ("Dr. Mehra", [], True), ("Dr. Patel on Monday", [], True), ("Dr. Anil Kumar", [], True),
    ("Dr. Priya Sharma", [], True),
    ("I am Sharma, book me in", [], False),  # may be the patient's own name
    ("can the doctor call me", [], False), ("see the dr tomorrow", [], False),
    ("Dr Monday 10 am", [], False),
])
def test_doctor_mentions(text, ids, unknown):
    m = c.find_doctor_mentions(text, c.list_doctors())
    assert (sorted(m.doctor_ids), m.unknown) == (ids, unknown)


def test_mention_label_and_shared_surname():
    text = "I want dr sharma at 2"
    (start, end, label), = c.find_doctor_mentions(text, c.list_doctors()).spans
    assert (text[start:end], label) == ("dr sharma", "Dr. Anil Sharma (D001)")
    c.add_doctor(DoctorIn(name="Ravi Sharma", department_id="orthopedics"))
    both = c.find_doctor_mentions(text, c.list_doctors())
    assert both.doctor_ids == ["D001", "D009"] and "D001 or D009" in both.spans[0][2]
    assert c.find_doctor_mentions("Dr. Ravi Sharma", c.list_doctors()).doctor_ids == ["D009"]


# --- routing -----------------------------------------------------------------

def ids(doctors):
    return [d.doctor_id for d in doctors]


def test_routing_order():
    pick = lambda mentioned=(), dep=None: ids(c.candidate_doctors("P001", list(mentioned), dep))
    assert pick() == ["D001", "D002"]                      # default department
    book(future(), "D005")
    assert pick() == ["D005"]                              # usual doctor
    f.set_patient_preference("P001", None, "pediatrics")
    assert pick() == ["D007", "D008"]                      # saved department
    f.set_patient_preference("P001", "D004", None)
    assert pick() == ["D004"]                              # saved doctor
    assert pick(dep="orthopedics") == ["D005", "D006"]     # needed department, usual first
    assert pick(dep="dermatology") == ["D004", "D003"]     # preferred doctor first
    assert pick(["D008"], "dermatology") == ["D008"]       # named doctor wins


def test_message_assignment_balances_and_avoids_doctors_on_leave():
    assign = lambda mentioned=(), dep=None: c.assign_doctor("P001", list(mentioned), dep).doctor_id
    assert assign(dep="dermatology") == "D003"
    f.insert_message(Message(message_id="M1", patient_id="P002", text="x",
                             status=MessageStatus.HITL_PENDING, assigned_doctor_id="D003"))
    assert assign(dep="dermatology") == "D004"             # fewer waiting
    today = datetime.now(IST).date()
    c.add_time_off("D004", TimeOffIn(start_date=today, end_date=today))
    assert assign(["D004"]) == "D003"                      # colleague covers
    c.add_time_off("D003", TimeOffIn(start_date=today, end_date=today))
    assert assign(["D004"]) not in ("D003", "D004")        # whole department away


# --- availability ------------------------------------------------------------

def options(doctors=("D001",), day=None, at=None, now=None, busy=()):
    found, exact = c.find_options([c.get_doctor(d) for d in doctors], day, at, busy, now or ist(MONDAY, 8))
    return [(o.doctor_id, o.start) for o in found], exact


def test_slots_use_clinic_time_not_utc():
    """Regression: at 3 PM in India the first version offered 10 AM the same day."""
    now = datetime(2026, 9, 7, 9, 30, tzinfo=timezone.utc)  # 15:00 IST
    assert options(now=now)[0][0] == ("D001", ist(MONDAY, 15))
    assert options(now=now + timedelta(minutes=1))[0][0] == ("D001", ist(MONDAY, 16))


def test_exact_time_is_offered_alone():
    tuesday = MONDAY + timedelta(days=1)
    assert options(day=tuesday, at=time(14)) == ([("D001", ist(tuesday, 14))], True)


def test_busy_doctor_offers_own_next_opening_and_a_colleague():
    book(ist(MONDAY, 14), "D001", "P002")
    found, exact = options(day=MONDAY, at=time(14))
    assert exact is False
    assert found == [("D001", ist(MONDAY, 15)), ("D002", ist(MONDAY, 14))]


def test_time_outside_all_hours_offers_the_next_opening():
    found, exact = options(day=MONDAY, at=time(20))
    assert (found, exact) == ([("D001", ist(MONDAY + timedelta(days=1), 8))], False)


def test_past_date_is_never_as_requested():
    found, exact = options(day=MONDAY - timedelta(days=30))
    assert found[0][1] >= ist(MONDAY, 8) and exact is False


def test_department_request_offers_one_time_per_doctor():
    found, exact = options(("D003", "D004"), day=MONDAY + timedelta(days=1))
    assert exact and found == [("D003", ist(date(2026, 9, 8), 8)), ("D004", ist(date(2026, 9, 8), 8))]


def test_doctor_away_for_the_whole_window_is_covered_by_a_colleague():
    c.add_time_off("D003", TimeOffIn(start_date=MONDAY, end_date=date(2099, 1, 1)))
    found, exact = options(("D003",), day=MONDAY)
    assert exact is False and [d for d, _ in found] == ["D004"]


def test_patient_is_not_offered_a_time_they_already_have():
    assert options(busy=[ist(MONDAY, 8)])[0][0] == ("D001", ist(MONDAY, 9))


def test_one_query_for_all_doctors_and_days(monkeypatch):
    calls = []

    class Spy:
        def find(self, *a):
            calls.append(a)
            return []

    monkeypatch.setattr(c, "_col", lambda name: Spy())
    doctors = [c.Doctor(doctor_id=i, name=i, department_id="x") for i in "abc"]
    c.free_slots(doctors, ist(MONDAY, 9), search_days=60)
    assert len(calls) == 1


def test_llm_dates_and_times_are_parsed_defensively():
    assert c.parse_date("2026-09-07") == MONDAY
    assert c.parse_time("14:00") == time(14) and c.parse_time("9:30") == time(9, 30)
    for bad in (None, "", "tomorrow", "2026-13-40", "25:00", "2 PM"):
        assert c.parse_date(bad) is None and c.parse_time(bad) is None


# --- offers ------------------------------------------------------------------

def test_the_tdd_example():
    """"I want Dr. Sharma tomorrow at 2 PM": book it, or offer another doctor."""
    when = future(hour=14)
    text, p = propose(Act.BOOK, doctors=["D001"], when=when)
    assert [(o.doctor_id, o.start) for o in p.options] == [("D001", when)] and "is open" in text
    book(when, "D001", "P002")
    text, p = propose(Act.BOOK, doctors=["D001"], when=when)
    assert "isn't available with Dr. Anil Sharma" in text
    assert ("D002", when) in [(o.doctor_id, o.start) for o in p.options]


def ask(patient="P001", action=Act.BOOK, **wish):
    return c.propose_appointment_change(patient, AppointmentWish(action=action, **wish))


DEPARTMENT_NAMES = ["General Medicine", "Dermatology", "Orthopedics", "Pediatrics"]


@pytest.mark.parametrize("action", [Act.BOOK, Act.RESCHEDULE])  # nothing to move: a new booking
def test_a_request_without_doctor_or_department_is_asked_who_to_see(action):
    reply = ask(action=action, wanted_date=future().date())
    assert reply.proposal is None and reply.choices == DEPARTMENT_NAMES
    assert reply.text.startswith("Which department or doctor would you like to see?")
    assert "- Dermatology: Dr. Kavya Rao, Dr. Arjun Mehta" in reply.text


def test_a_preference_or_usual_doctor_is_never_assumed():
    book(future(), "D005")
    assert ask().proposal is None
    f.set_patient_preference("P001", "D003", None)
    assert ask().proposal is None and ask().choices == ["Dr. Kavya Rao", *DEPARTMENT_NAMES]
    f.set_patient_preference("P001", None, "pediatrics")
    assert ask().choices == ["Pediatrics", *DEPARTMENT_NAMES[:3]]


def test_unknown_doctor_is_explained():
    reply = ask(unknown_doctor=True)
    assert reply.text.startswith("I couldn't find that doctor at this clinic. Which department")
    reply = ask(unknown_doctor=True, department_id="dermatology")
    assert "couldn't find" in reply.text and reply.proposal.options


def test_a_department_without_doctors_is_never_swapped_for_another():
    c.add_department(DepartmentIn(name="Eye Care"))
    reply = ask(department_id="eye-care")
    assert reply.proposal is None and "no doctor in Eye Care" in reply.text and "Eye Care" not in reply.choices


def test_reschedule_keeps_or_changes_the_doctor():
    book(future(), "D003")
    _, p = propose(Act.RESCHEDULE, when=future(hour=15))
    assert p.options[0].doctor_id == "D003" and p.current.doctor_id == "D003"
    _, p = propose(Act.RESCHEDULE, department_id="dermatology")
    assert {o.doctor_id for o in p.options} == {"D003"}
    _, p = propose(Act.RESCHEDULE, doctors=["D002"], when=future())  # same time, other doctor
    assert (p.options[0].doctor_id, p.options[0].start) == ("D002", future())


def test_several_appointments():
    book(future(0), "D001"), book(future(2), "D003")
    text, p = propose(Act.RESCHEDULE, when=future(4))
    assert p is None and "more than one appointment" in text
    _, p = propose(Act.RESCHEDULE, doctors=["D003"], when=future(4))
    assert p.current.start == future(2)
    _, p = propose(Act.CANCEL)
    assert len(p.options) == 2
    _, p = propose(Act.CANCEL, mentioned=["D003"])
    assert [o.doctor_id for o in p.options] == ["D003"]
    _, p = propose(Act.CANCEL, when=future(0))
    assert [o.doctor_id for o in p.options] == ["D001"]
    text, p = propose(Act.VIEW)
    assert p is None and "Dr. Anil Sharma (General Medicine)" in text and "Dr. Kavya Rao" in text


def test_replies_without_an_offer():
    book(datetime(2025, 1, 1, 9, tzinfo=timezone.utc))  # past ones don't count
    assert "couldn't find" in propose(Act.CANCEL)[0]
    assert "no upcoming" in propose(Act.VIEW)[0]


# --- confirming, and what is stored ------------------------------------------

def answer(mid, patient="P001", accept=True, option=0):
    return c.answer_proposal(mid, patient, accept, option)


def said(message):
    return [(e.sender.value, e.text) for e in message.follow_ups]


def test_booking_is_made_and_the_whole_exchange_is_stored(db):
    mid = offer(Act.BOOK, doctors=["D003"], when=future())
    assert db["appointments"].count_documents({}) == 0
    m = answer(mid)
    assert m.proposal.status == ProposalStatus.CONFIRMED and m.proposal.chosen == 0
    assert m.proposal.answered_at is not None
    (who, yes), (clinic, done) = said(m)
    assert who == "PATIENT" and yes == m.proposal.label(m.proposal.options[0])
    assert yes.startswith("Monday, ") and yes.endswith(" at 10:00 AM with Dr. Kavya Rao")
    assert f"- {yes} (Dermatology)" in m.final_response  # the same words in the offer
    assert clinic == "CLINIC" and done.startswith("Booked: Monday")
    a = c.get_upcoming_appointments("P001")[0]
    assert (a.doctor_id, a.start) == ("D003", future())
    assert [(e.action, e.message_id) for e in a.history] == [("BOOK", mid)]


def test_declining_is_stored_and_changes_nothing(db):
    m = answer(offer(Act.BOOK), accept=False)
    assert m.proposal.status == ProposalStatus.DECLINED and m.proposal.answered_at is not None
    assert said(m) == [("PATIENT", "No, thanks"), ("CLINIC", "No changes were made.")]
    assert db["appointments"].count_documents({}) == 0


def test_the_chosen_option_is_the_one_booked():
    book(future(hour=14), "D001", "P002")
    mid = offer(Act.BOOK, doctors=["D001"], when=future(hour=14))
    assert "Dr. Meera Iyer" in answer(mid, option=1).follow_ups[-1].text
    assert c.get_upcoming_appointments("P001")[0].doctor_id == "D002"


def test_cancel_and_reschedule_change_the_appointment_and_its_history():
    a = book(future())
    answer(offer(Act.RESCHEDULE, doctors=["D002"], when=future(hour=15)))
    moved = c.get_appointment(a.appointment_id)
    assert (moved.start, moved.doctor_id) == (future(hour=15), "D002")
    m = answer(offer(Act.CANCEL))
    assert m.follow_ups[0].text.startswith("Cancel Monday")
    done = c.get_appointment(a.appointment_id)
    assert done.status == "CANCELLED" and [e.action for e in done.history] == ["RESCHEDULE", "CANCEL"]


def test_an_offer_works_only_once_for_its_patient_after_approval(db):
    mid = offer(Act.BOOK)
    assert answer(mid, "P002") is None and answer(mid, option=9) is None
    assert answer(mid) is not None and answer(mid) is None and answer(mid, accept=False) is None
    assert db["appointments"].count_documents({}) == 1
    assert len(f.get_message(mid).follow_ups) == 2
    assert answer(offer(Act.BOOK, status=MessageStatus.HITL_PENDING)) is None


def test_same_slot_offered_twice_only_first_gets_it():
    first = offer(Act.BOOK, doctors=["D001"], when=future())
    second = offer(Act.BOOK, "P002", doctors=["D001"], when=future())
    assert answer(first).proposal.status == ProposalStatus.CONFIRMED
    late = answer(second, "P002")
    assert late.proposal.status == ProposalStatus.FAILED and "just taken" in late.follow_ups[-1].text


def test_database_blocks_double_booking():
    book(future())
    with pytest.raises(DuplicateKeyError):
        book(future(), "D001", "P002")   # doctor is taken
    with pytest.raises(DuplicateKeyError):
        book(future(), "D002", "P001")   # patient is elsewhere


def test_stale_offers_do_nothing():
    a = book(future())
    old_cancel = offer(Act.CANCEL)
    answer(offer(Act.RESCHEDULE, when=future(hour=15)))
    assert answer(old_cancel).proposal.status == ProposalStatus.FAILED
    assert c.get_appointment(a.appointment_id).status == "BOOKED"
    mid = offer(Act.BOOK, "P002", doctors=["D003"], when=future())
    c.add_time_off("D003", TimeOffIn(start_date=future().date(), end_date=future().date()))
    late = answer(mid, "P002")
    assert late.proposal.status == ProposalStatus.FAILED and "no longer available" in late.follow_ups[-1].text


# --- restarts and the upgrade ------------------------------------------------

def test_failure_hands_over_unfinished_messages_only():
    f.insert_message(Message(message_id="M1", patient_id="P001", text="x"))
    f.insert_message(Message(message_id="M2", patient_id="P001", text="x", status=MessageStatus.AUTO_SENT))
    assert [c.fail_to_hitl(i, "why") for i in ("M1", "M2", "M3")] == [True, False, False]
    m = f.get_message("M1")
    assert m.status == MessageStatus.HITL_PENDING and m.assigned_doctor_id == "D001"
    assert f.get_message("M2").status == MessageStatus.AUTO_SENT


@pytest.mark.parametrize("made,status", [(True, "CONFIRMED"), (False, "FAILED")])
def test_restart_during_a_confirmation_reports_what_really_happened(db, made, status):
    mid = offer(Act.BOOK)
    db["messages"].update_one({"message_id": mid}, {"$set": {"proposal.status": "PROCESSING"}})
    if made:
        c.insert_appointment(Appointment(
            appointment_id="A1", patient_id="P001", doctor_id="D001", start=future(), end=future(),
            history=[AppointmentEvent(action=Act.BOOK, doctor_id="D001", start=future(), message_id=mid)]))
    assert c.finish_interrupted_offers() == 0  # it may still be running
    assert c.finish_interrupted_offers(older_than=timedelta(seconds=-1)) == 1
    assert f.get_message(mid).proposal.status == status


def test_milestone_1_messages_are_upgraded(db):
    def old(mid, action, status, outcome, **p):
        doc = Message(message_id=mid, patient_id="P001", text="x", status=MessageStatus.AUTO_SENT).model_dump()
        for new_field in ("follow_ups", "assigned_doctor_id", "assigned_doctor_name", "department_id"):
            doc.pop(new_field)
        doc["proposal"] = {"action": action, "appointment_id": None, "current_start": None, "start": None,
                           "end": None, "status": status, "outcome": outcome, **p}
        db["messages"].insert_one(doc)

    a = book(future())
    slot = dict(start=future(hour=15), end=future(hour=16))
    old("DONE", "BOOK", "CONFIRMED", "Booked: some day.", **slot)
    old("NO", "BOOK", "DECLINED", "No changes were made.", **slot)
    old("OPEN", "CANCEL", "PENDING", None, appointment_id=a.appointment_id, current_start=a.start)
    old("MOVE", "RESCHEDULE", "PENDING", None, appointment_id=a.appointment_id, current_start=a.start, **slot)
    db["doctors"].delete_one({"doctor_id": "D001"})  # the backend may start before seeding
    assert c.migrate_from_milestone_1() == 4 and c.migrate_from_milestone_1() == 0
    done = f.get_message("DONE")
    seed.seed()
    assert "with Dr. Sharma" in said(done)[0][1]
    assert  said(done)[1] == ("CLINIC", "Booked: some day.")
    assert said(f.get_message("NO"))[0] == ("PATIENT", "No, thanks")
    assert answer("MOVE").proposal.status == ProposalStatus.CONFIRMED  # still usable
    assert c.get_appointment(a.appointment_id).start == slot["start"]
    assert answer("OPEN").proposal.status == ProposalStatus.FAILED     # it moved meanwhile


# --- timings for one month ----------------------------------------------------

@pytest.mark.parametrize("question,hours", [
    ("What will your weekday timings be in June?", "8 AM-12 PM"), ("how late are you open in January", "9 AM-1 PM"),
    ("are you open in may", "8 AM-12 PM"), ("What are the summer timings?", "8 AM-12 PM"),
])
def test_a_question_about_one_month_gets_only_that_seasons_hours(question, hours):
    for today in (date(2026, 12, 28), date(2026, 6, 1)):
        text = c.clinic_timings(today, question)
        assert hours in text and "Not current" not in text and "Current" not in text


@pytest.mark.parametrize("question", ["May I come in now?", "May I bring my son?", "timings today and in June", "summer or winter?"])
def test_other_questions_get_both_seasons(question):
    assert c.clinic_timings(question=question) == c.clinic_timings()


# --- priority queue -----------------------------------------------------------

RULES = ReviewRules()


def waiting(mid="M1", risk="LOW", doctor="D001", **fields):
    m = Message(**{"message_id": mid, "patient_id": "P001", "text": "x", "risk": risk, "intent": "CLINIC_INFORMATION",
                   "status": MessageStatus.HITL_PENDING, "assigned_doctor_id": doctor, "assigned_doctor_name": "Dr. X",
                   "draft_response": "draft", **fields})
    f.insert_message(m)
    return m


def test_priority():
    of = lambda **k: c.priority_of(Message(message_id="M", patient_id="P001", text="x", **{"intent": "GENERAL_QUERY", **k}))
    assert of(risk="HIGH") == of(risk=None) == of(risk="LOW", escalated=True) == Priority.URGENT
    assert of(risk="MEDIUM") == of(risk="LOW", intent="PRESCRIPTION_REFILL") == Priority.SOON
    assert of(risk="LOW") == Priority.ROUTINE
    a_file = {"file_id": "F", "name": "a.pdf", "content_type": "application/pdf", "size": 1}
    assert of(risk="LOW", attachments=[a_file]) == Priority.SOON  # it could say anything


@pytest.mark.parametrize("start,minutes,due", [
    (ist(MONDAY, 9), 60, ist(MONDAY, 10)),
    (ist(MONDAY, 11), 120, ist(MONDAY, 14)),                                  # over lunch
    (ist(MONDAY, 20), 60, ist(MONDAY + timedelta(days=1), 9)),                # after closing
    (ist(SUNDAY, 10), 120, ist(MONDAY, 9)),                                   # short Sunday
    (ist(date(2026, 9, 30), 16), 120, ist(date(2026, 10, 1), 10)),            # into the winter hours
])
def test_deadlines_count_clinic_hours_only(start, minutes, due):
    assert c.add_clinic_time(start.astimezone(timezone.utc), minutes) == due


def test_queue_is_urgent_first_then_by_deadline():
    long_ago = utcnow() - timedelta(days=10)
    waiting("new-soon", "MEDIUM"), waiting("new-routine")
    waiting("old-routine", created_at=long_ago)
    waiting("high", "HIGH"), waiting("crashed", None, created_at=long_ago)
    queue = c.doctor_queue("D001")
    assert [i.message_id for i in queue] == ["crashed", "high", "old-routine", "new-soon", "new-routine"]
    assert [i.overdue for i in queue] == [True, False, True, False, False]


@pytest.mark.parametrize("assigned,risk,days,share,seen", [
    ("D001", "LOW", 0, True, True), ("D002", "LOW", 0, True, False), ("D002", "MEDIUM", 0, True, False),
    ("D002", "HIGH", 0, True, True), ("D002", None, 0, True, True), (None, "LOW", 0, True, True),
    ("D002", "LOW", 10, True, True), ("D002", "LOW", 10, False, False),      # overdue
])
def test_who_sees_a_message(assigned, risk, days, share, seen):
    c.save_review_rules(ReviewRules(share_overdue=share))
    waiting(risk=risk, doctor=assigned, created_at=utcnow() - timedelta(days=days))
    assert bool(c.doctor_queue("D001")) is seen
    if not seen:  # and what they can't see they can't answer either
        with pytest.raises(c.ForbiddenError):
            c.answer_message("M1", DoctorRespondIn(doctor_id="D001", final_response="hi"))


def test_review_rules_are_checked_and_saved():
    assert c.get_review_rules() == RULES
    changed = ReviewRules(review_intents=["SCHEDULING"], urgent_minutes=5)
    c.save_review_rules(changed)
    assert c.get_review_rules() == changed
    for wrong in ({"urgent_minutes": 600}, {"review_intents": ["MEDICAL_ADVICE"]}, {"soon_minutes": 0}):
        with pytest.raises(ValidationError):
            ReviewRules(**wrong)


# --- reject, escalate, hand over ----------------------------------------------

def test_a_rejected_draft_is_gone_but_the_message_still_waits():
    _, proposal = propose(Act.BOOK, department_id="dermatology")
    waiting(proposal=proposal, appointment_request={"action": "BOOK"}, source_citations=["A"],
            validation={"grounded": False, "unsupported_claims": ["x"]})
    m = c.reject_draft("M1", RejectIn(doctor_id="D001", reason="Wrong information"))
    assert (m.status, m.draft_response, m.proposal, m.appointment_request, m.validation) == (
        MessageStatus.HITL_PENDING, None, None, None, None)
    event, = m.review_history
    assert (event.action, event.by, event.note, event.draft) == ("REJECT", "D001", "Wrong information", "draft")
    with pytest.raises(c.ClinicRuleError, match="no draft"):
        c.reject_draft("M1", RejectIn(doctor_id="D001", reason="again"))
    m = c.answer_message("M1", DoctorRespondIn(doctor_id="D001", final_response="my own"))
    assert m.status == MessageStatus.HITL_RESOLVED and [e.action for e in m.review_history] == ["REJECT", "EDIT"]


@pytest.mark.parametrize("warn", [True, False])
def test_escalation_reaches_the_same_department_only(warn):
    waiting(created_at=utcnow() - timedelta(hours=1))
    assert c.doctor_queue("D002") == []
    m = c.escalate("M1", EscalateIn(doctor_id="D001", reason="sounds serious", warn_patient=warn), "notice")
    assert m.patient_notice == ("notice" if warn else None)
    assert m.review_history[-1].to_name == "General Medicine"
    item, = c.doctor_queue("D002")
    assert item.priority == Priority.URGENT and not item.overdue  # the clock starts at the escalation
    assert item.shared_with == "DEPARTMENT"
    assert all(c.doctor_queue(d) == [] for d in ("D003", "D005", "D007"))
    with pytest.raises(c.ForbiddenError):
        c.answer_message("M1", DoctorRespondIn(doctor_id="D005", final_response="hi"))
    with pytest.raises(c.ClinicRuleError, match="already urgent"):
        c.escalate("M1", EscalateIn(doctor_id="D002", reason="x"), "notice")
    assert c.answer_message("M1", DoctorRespondIn(doctor_id="D002", final_response="hi")).resolved_by == "D002"


@pytest.mark.parametrize("away", ["leave", "inactive"])
def test_escalation_with_no_colleague_there_reaches_everyone(away):
    waiting()
    today = datetime.now(IST).date()
    if away == "leave":
        c.add_time_off("D002", TimeOffIn(start_date=today, end_date=today))
    else:
        c.set_doctor_active("D002", False)
    m = c.escalate("M1", EscalateIn(doctor_id="D001", reason="x"), "notice")
    assert m.review_history[-1].to_name == "every doctor" and len(c.doctor_queue("D005")) == 1


def test_an_escalation_follows_a_hand_over():
    waiting()
    c.escalate("M1", EscalateIn(doctor_id="D001", reason="x"), "notice")
    c.assign_message("M1", AssignIn(doctor_id="D002", to_doctor_id="D003"))
    assert [d for d in ("D001", "D002", "D003", "D004", "D005") if c.doctor_queue(d)] == ["D003", "D004"]


def test_an_escalation_nobody_answers_in_time_reaches_everyone():
    waiting()
    c.escalate("M1", EscalateIn(doctor_id="D001", reason="x"), "notice")
    f._col("messages").update_one({}, {"$set": {"review_history.0.at": utcnow() - timedelta(hours=1)}})
    assert len(c.doctor_queue("D005")) == 1
    c.save_review_rules(ReviewRules(share_overdue=False))
    assert c.doctor_queue("D005") == [] and len(c.doctor_queue("D002")) == 1


def test_handing_over_and_taking_over():
    waiting()
    m = c.assign_message("M1", AssignIn(doctor_id="D001", to_doctor_id="D003", note="skin"))
    assert (m.assigned_doctor_id, m.assigned_doctor_name) == ("D003", "Dr. Kavya Rao")
    assert (m.review_history[0].to_name, m.review_history[0].note) == ("Dr. Kavya Rao", "skin")
    assert c.doctor_queue("D001") == [] and len(c.doctor_queue("D003")) == 1
    with pytest.raises(c.ForbiddenError):  # no longer theirs
        c.assign_message("M1", AssignIn(doctor_id="D001", to_doctor_id="D002"))
    waiting("M2", "HIGH", "D002")
    assert c.assign_message("M2", AssignIn(doctor_id="D001", to_doctor_id="D001")).assigned_doctor_id == "D001"


def test_nobody_gets_a_message_they_cannot_answer():
    waiting()
    today = datetime.now(IST).date()
    c.add_time_off("D002", TimeOffIn(start_date=today, end_date=today))
    c.set_doctor_active("D004", False)
    for to, error, why in (("D001", c.ClinicRuleError, "already with"), ("D002", c.ClinicRuleError, "on leave"),
                           ("D004", c.ForbiddenError, "not active"), ("D999", c.NotFoundError, "Unknown")):
        with pytest.raises(error, match=why):
            c.assign_message("M1", AssignIn(doctor_id="D001", to_doctor_id=to))


def test_nothing_can_be_done_with_an_answered_message():
    waiting()
    c.answer_message("M1", DoctorRespondIn(doctor_id="D001", final_response="draft"))
    for act in (lambda: c.reject_draft("M1", RejectIn(doctor_id="D001", reason="x")),
                lambda: c.escalate("M1", EscalateIn(doctor_id="D001", reason="x"), "n"),
                lambda: c.assign_message("M1", AssignIn(doctor_id="D001", to_doctor_id="D002")),
                lambda: c.answer_message("M1", DoctorRespondIn(doctor_id="D001", final_response="x"))):
        with pytest.raises(c.ClinicRuleError, match="already resolved"):
            act()
    assert [e.action for e in f.get_message("M1").review_history] == ["APPROVE"]
