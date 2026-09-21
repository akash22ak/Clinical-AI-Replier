"""
Small, readable IDs for the demo (P001, A001, M0001...) instead of raw UUIDs,
so logs/UI stay easy to eyeball during a walkthrough.
"""
import uuid


def new_message_id() -> str:
    return f"M{uuid.uuid4().hex[:10].upper()}"


def new_appointment_id() -> str:
    return f"A{uuid.uuid4().hex[:8].upper()}"


def new_patient_id() -> str:
    return f"P{uuid.uuid4().hex[:6].upper()}"
