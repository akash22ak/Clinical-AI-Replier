"""
Seed MongoDB with a handful of fake patients + appointments so the demo has
something to talk about. Run with: `python -m app.db.seed`
"""
from datetime import datetime, timezone, timedelta

from app.db.crud import insert_appointment, upsert_patient
from app.db.ids import new_appointment_id
from app.db.mongo import ensure_indexes

DOCTOR_ID = "D001"

PATIENTS = [
    {
        "patient_id": "P001",
        "name": "John Doe",
        "dob": "1995-04-10",
        "email": "john@example.com",
        "phone": "9876543210",
    },
    {
        "patient_id": "P002",
        "name": "Priya Nair",
        "dob": "1988-11-02",
        "email": "priya@example.com",
        "phone": "9123456780",
    },
    {
        "patient_id": "P003",
        "name": "Alex Kim",
        "dob": "2001-06-23",
        "email": "alex@example.com",
        "phone": "9988776655",
    },
]


def _next_weekday(target_hour: int) -> datetime:
    tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
    return tomorrow.replace(hour=target_hour, minute=0, second=0, microsecond=0)


def seed() -> None:
    ensure_indexes()

    for p in PATIENTS:
        upsert_patient(p)

    # One pre-existing appointment for P001 so "reschedule" scenarios have
    # something to act on.
    start = _next_weekday(10)
    insert_appointment(
        {
            "appointment_id": new_appointment_id(),
            "patient_id": "P001",
            "doctor_id": DOCTOR_ID,
            "start": start,
            "end": start + timedelta(hours=1),
            "status": "BOOKED",
        }
    )

    print(f"Seeded {len(PATIENTS)} patients and 1 appointment for doctor {DOCTOR_ID}.")


if __name__ == "__main__":
    seed()
