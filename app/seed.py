"""
Demo data. Safe to run repeatedly:
    python -m app.seed            # add/refresh demo patients + one appointment
    python -m app.seed --reset    # DELETE patients, appointments and messages first
"""
import argparse

from app.config import get_settings
from app.data import Appointment, Patient, utcnow
from app.functions import (
    _col,
    ensure_indexes,
    find_first_available_slot,
    get_upcoming_appointments,
    insert_appointment,
    new_appointment_id,
    upsert_patient,
)

PATIENTS = [
    Patient(patient_id="P001", name="John Doe", dob="1995-04-10",
            email="john@example.com", phone="9876543210"),
    Patient(patient_id="P002", name="Priya Nair", dob="1988-11-02",
            email="priya@example.com", phone="9123456780"),
    Patient(patient_id="P003", name="Alex Kim", dob="2001-06-23",
            email="alex@example.com", phone="9988776655"),
]


def seed(reset: bool = False) -> None:
    if reset:
        for name in ("patients", "appointments", "messages"):
            _col(name).drop()
    ensure_indexes()
    for patient in PATIENTS:
        upsert_patient(patient)

    # P001 needs something to reschedule or cancel; don't add a second one.
    if not get_upcoming_appointments("P001"):
        doctor_id = get_settings().doctor_id
        start, end = find_first_available_slot(doctor_id, earliest=utcnow())
        insert_appointment(Appointment(
            appointment_id=new_appointment_id(), patient_id="P001",
            doctor_id=doctor_id, start=start, end=end,
        ))
    print(f"Seeded {len(PATIENTS)} patients; P001 has an upcoming appointment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true",
                        help="delete all patients, appointments and messages first")
    seed(reset=parser.parse_args().reset)
