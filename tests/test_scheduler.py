from datetime import datetime

import pytest

from app.appointments import scheduler


def _monday_9am() -> datetime:
    # 2026-09-07 is a Monday
    return datetime(2026, 9, 7, 9, 0)


def _sunday_9am() -> datetime:
    # 2026-09-06 is a Sunday
    return datetime(2026, 9, 6, 9, 0)


def test_weekday_slots_exclude_lunch_hour():
    slots = scheduler.slots_for_day(_monday_9am())
    starts = [s.hour for s, _ in slots]
    assert 12 not in starts
    assert starts == [9, 10, 11, 13, 14, 15, 16]


def test_sunday_slots_only_two_hours_no_lunch_exclusion_needed():
    slots = scheduler.slots_for_day(_sunday_9am())
    starts = [s.hour for s, _ in slots]
    assert starts == [9, 10]


def test_find_first_available_slot_skips_booked(monkeypatch):
    monday = _monday_9am()

    def fake_get_appointments(doctor_id, day_start, day_end):
        # 9-10 is booked; 10-11 should be offered next.
        return [{"start": monday.replace(hour=9), "end": monday.replace(hour=10)}]

    monkeypatch.setattr(scheduler, "get_appointments_for_doctor", fake_get_appointments)

    slot = scheduler.find_first_available_slot("D001", earliest=monday)
    assert slot is not None
    assert slot[0].hour == 10


def test_find_first_available_slot_none_booked_returns_earliest(monkeypatch):
    monday = _monday_9am()

    monkeypatch.setattr(scheduler, "get_appointments_for_doctor", lambda *a, **k: [])

    slot = scheduler.find_first_available_slot("D001", earliest=monday)
    assert slot == (monday.replace(hour=9), monday.replace(hour=10))


def test_is_slot_available_rejects_lunch_hour(monkeypatch):
    monkeypatch.setattr(scheduler, "get_appointments_for_doctor", lambda *a, **k: [])
    lunch_slot = _monday_9am().replace(hour=12)
    assert scheduler.is_slot_available("D001", lunch_slot) is False


def test_is_slot_available_rejects_sunday_afternoon(monkeypatch):
    monkeypatch.setattr(scheduler, "get_appointments_for_doctor", lambda *a, **k: [])
    sunday_afternoon = _sunday_9am().replace(hour=14)
    assert scheduler.is_slot_available("D001", sunday_afternoon) is False
