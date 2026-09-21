"""
Deterministic appointment scheduling per FR-12 / Assumptions.

Rules:
  - Monday-Saturday: 09:00-17:00, 1-hour slots, EXCLUDING 12:00-13:00 (lunch).
  - Sunday: 09:00-11:00, 1-hour slots, NO lunch break.
  - Appointments are sequential, 1 hour each.
  - Booking picks the first available slot on or after a requested time.

This module is intentionally pure/deterministic -- the LLM never touches
slot math. It only extracts intent (patient wants doctor=D001, date=X);
this module decides what's actually bookable.
"""
from datetime import datetime, timedelta

from app.db.crud import get_appointments_for_doctor

SUNDAY = 6  # datetime.weekday(): Monday=0 ... Sunday=6


def slots_for_day(day: datetime) -> list[tuple[datetime, datetime]]:
    """All candidate 1-hour slots for a given calendar day (ignores bookings)."""
    day = day.replace(hour=0, minute=0, second=0, microsecond=0)

    if day.weekday() == SUNDAY:
        start_hours = [9, 10]  # 09:00-10:00, 10:00-11:00
    else:
        start_hours = [h for h in range(9, 17) if h != 12]  # skip 12:00-13:00 lunch

    return [
        (day.replace(hour=h), day.replace(hour=h) + timedelta(hours=1))
        for h in start_hours
    ]


def find_first_available_slot(
    doctor_id: str,
    earliest: datetime,
    search_days: int = 14,
) -> tuple[datetime, datetime] | None:
    """
    Scan forward from `earliest`, day by day, and return the first slot that
    isn't already booked. Returns None if nothing found within search_days.
    """
    day_cursor = earliest.replace(hour=0, minute=0, second=0, microsecond=0)

    for _ in range(search_days):
        day_start = day_cursor
        day_end = day_cursor + timedelta(days=1)
        booked = get_appointments_for_doctor(doctor_id, day_start, day_end)
        booked_starts = {b["start"] for b in booked}

        for slot_start, slot_end in slots_for_day(day_cursor):
            if slot_start < earliest:
                continue
            if slot_start not in booked_starts:
                return slot_start, slot_end

        day_cursor += timedelta(days=1)

    return None


def is_slot_available(doctor_id: str, slot_start: datetime) -> bool:
    """Check one specific requested slot (e.g. patient asked for '2 PM tomorrow')."""
    slot_end = slot_start + timedelta(hours=1)
    valid_slots = {s for s, _ in slots_for_day(slot_start)}
    if slot_start not in valid_slots:
        return False  # outside clinic hours / during lunch

    day_start = slot_start.replace(hour=0, minute=0, second=0, microsecond=0)
    day_end = day_start + timedelta(days=1)
    booked = get_appointments_for_doctor(doctor_id, day_start, day_end)
    return slot_start not in {b["start"] for b in booked}
