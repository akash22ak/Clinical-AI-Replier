"""
Demo data. Safe to run repeatedly: adds what is missing, never overwrites
doctors, leave or preferences you changed.
    python -m app.seed
    python -m app.seed --new-password             # new password for the demo logins
    python -m app.seed --clinic north --name "North Clinic"    # one more clinic
    python -m app.seed --reset    # DELETE everything of the clinic first
"""
import argparse
import secrets

from app.clinic import (
    find_options,
    get_doctor,
    get_upcoming_appointments,
    insert_appointment,
    migrate_from_milestone_1,
)
from app.auth import ensure_demo_accounts
from app.config import get_settings
from app.data import Account, Appointment, Clinic, Department, Doctor, Patient, Role
from app.functions import (
    MAIN_CLINIC,
    _col,
    _shared,
    add_patient_if_missing,
    current_clinic,
    ensure_indexes,
    ensure_shared_indexes,
    list_clinics,
    new_appointment_id,
    save_clinic,
    use_clinic,
)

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


def demo_accounts() -> list[Account]:
    """One login per demo person, plus an admin. Usernames are shared by all clinics."""
    clinic_id = current_clinic()
    prefix = "" if clinic_id == MAIN_CLINIC else f"{clinic_id}-"
    people = [("admin", "Clinic Admin", Role.ADMIN, None)]
    people += [(d.doctor_id, d.name, Role.DOCTOR, d.doctor_id) for d in DOCTORS]
    people += [(p.patient_id, p.name, Role.PATIENT, p.patient_id) for p in PATIENTS]
    return [Account(username=f"{prefix}{u}".lower(), name=n, role=r, clinic_id=clinic_id, person_id=i, demo=True)
            for u, n, r, i in people]


def delete_clinic_data() -> None:
    names = [d["username"] for d in _shared("users").find({"clinic_id": current_clinic()})]
    for name in ("users", "sessions", "login_attempts"):
        _shared(name).delete_many({"username": {"$in": names}})
    for name in ("patients", "appointments", "messages", "departments", "doctors", "settings", "files", "activity"):
        _col(name).drop()


def seed(reset: bool = False, new_password: bool = False) -> None:
    """The current clinic."""
    if reset:
        delete_clinic_data()
    ensure_shared_indexes()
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

    password = get_settings().demo_password or secrets.token_urlsafe(9)
    if done := ensure_demo_accounts(demo_accounts(), password, new_password):
        print(f"\nDemo logins: {', '.join(done)}\nPassword for all of them: {password}\n"
              "Write it down: it is not stored anywhere.")
    else:
        print("The demo logins exist already. Forgot the password? Run: python -m app.seed --new-password")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true",
                        help="first delete all data of the clinic, including doctors, logins and messages")
    parser.add_argument("--new-password", action="store_true", help="set a new password for the demo logins")
    parser.add_argument("--clinic", default=MAIN_CLINIC, help="short ID of the clinic: small letters and digits")
    parser.add_argument("--name", default="", help="name of the clinic, for a new one")
    args = parser.parse_args()
    known = {c.clinic_id: c.name for c in list_clinics()}
    if args.clinic not in known and not args.name:
        parser.error("a new clinic needs a --name")
    save_clinic(Clinic(clinic_id=args.clinic, name=args.name or known[args.clinic]))
    with use_clinic(args.clinic):
        seed(reset=args.reset, new_password=args.new_password)
