"""
Demo data. Safe to run repeatedly: adds what is missing, never overwrites
doctors, leave or preferences you changed.
    python -m app.seed
    python -m app.seed --reset    # DELETE everything in the database first
"""
import argparse

from app.clinic import (
    find_options,
    get_doctor,
    get_upcoming_appointments,
    insert_appointment,
    migrate_from_milestone_1,
)
from app.data import Appointment, Department, Doctor, Patient
from app.functions import _col, add_patient_if_missing, ensure_indexes, new_appointment_id

DEPARTMENTS = [
    Department(
        department_id="general-medicine", name="General Medicine", is_default=True,
        description="Fever, infections, check-ups, blood pressure, diabetes and anything unclear",
        keywords=["general physician", "general doctor", "family doctor", "GP", "fever",
                  "checkup", "check-up", "blood pressure", "diabetes"]),
    Department(
        department_id="dermatology", name="Dermatology", description="Skin, hair and nails",
        keywords=["dermatologist", "skin", "rash", "acne", "eczema", "hair loss"]),
    Department(
        department_id="orthopedics", name="Orthopedics", description="Bones, joints and muscles",
        keywords=["orthopedic", "orthopaedic", "orthopaedics", "bone", "joint", "knee",
                  "fracture", "back pain"]),
    Department(
        department_id="pediatrics", name="Pediatrics", description="Babies, children and teenagers",
        keywords=["pediatrician", "paediatrician", "paediatrics", "child", "children", "kid",
                  "baby", "my son", "my daughter"]),
]


def doctor(doctor_id: str, name: str, department_id: str, profile: str) -> Doctor:
    return Doctor(doctor_id=doctor_id, name=name, department_id=department_id, profile=profile)


DOCTORS = [
    doctor("D001", "Dr. Anil Sharma", "general-medicine", "General physician"),  # Milestone 1's only doctor
    doctor("D002", "Dr. Meera Iyer", "general-medicine", "General physician, diabetes care"),
    doctor("D003", "Dr. Kavya Rao", "dermatology", "Skin and hair specialist"),
    doctor("D004", "Dr. Arjun Mehta", "dermatology", "Skin specialist"),
    doctor("D005", "Dr. Vikram Singh", "orthopedics", "Bone and joint surgeon"),
    doctor("D006", "Dr. Neha Kapoor", "orthopedics", "Sports injuries and physiotherapy"),
    doctor("D007", "Dr. Farah Khan", "pediatrics", "Children's doctor"),
    doctor("D008", "Dr. Rohan Das", "pediatrics", "Newborns and children"),
]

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
        for name in ("patients", "appointments", "messages", "departments", "doctors", "settings", "files"):
            _col(name).drop()
    ensure_indexes()
    for d in DEPARTMENTS:
        _col("departments").update_one(
            {"department_id": d.department_id}, {"$setOnInsert": d.model_dump()}, upsert=True)
    for d in DOCTORS:
        _col("doctors").update_one(
            {"doctor_id": d.doctor_id}, {"$setOnInsert": d.model_dump(mode="json")}, upsert=True)
    for p in PATIENTS:
        add_patient_if_missing(p)
    migrated = migrate_from_milestone_1()

    # P001 needs something to reschedule or cancel; don't add a second one.
    if not get_upcoming_appointments("P001"):
        options, _ = find_options([get_doctor("D001")])
        if options:
            insert_appointment(Appointment(
                appointment_id=new_appointment_id(), patient_id="P001",
                doctor_id="D001", start=options[0].start, end=options[0].end))
    print(f"Seeded {len(DEPARTMENTS)} departments, {len(DOCTORS)} doctors and "
          f"{len(PATIENTS)} patients." + (f" Upgraded {migrated} old messages." if migrated else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true",
                        help="delete all clinic data, including doctors, leave and messages, first")
    seed(reset=parser.parse_args().reset)
