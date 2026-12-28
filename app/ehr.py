"""
Reads a patient's record from an external EHR that speaks FHIR R4, the common
standard. Read only, shown to doctors only, and never given to the AI.

A small demo EHR for testing, with records demo-1, demo-2 and demo-3:
    python -m app.ehr            and in .env: EHR_BASE_URL=http://localhost:8090
"""
import re

import httpx

from app.clinic import ClinicRuleError, NotFoundError
from app.config import get_settings
from app.data import HealthRecord, Patient
from app.functions import _col, get_patient

LIMIT = 100
# FHIR's own rule for IDs. It also keeps "../" and "?" out of the address.
_ID = re.compile(r"[A-Za-z0-9\-.]{1,64}")


class EhrError(RuntimeError):
    pass


def _get(path: str, **params) -> dict:
    s = get_settings()
    if not s.ehr_base_url:
        raise ClinicRuleError("No external health record system is set up (EHR_BASE_URL).")
    headers = {"Accept": "application/fhir+json"}
    if s.ehr_token:
        headers["Authorization"] = f"Bearer {s.ehr_token}"
    try:
        r = httpx.get(f"{s.ehr_base_url.rstrip('/')}/{path}", params=params, headers=headers, timeout=10)
        if r.status_code in (404, 410):
            raise NotFoundError("This record doesn't exist in the health record system.")
        return r.raise_for_status().json()
    except (httpx.HTTPError, ValueError) as exc:
        raise EhrError("The health record system can't be reached right now.") from exc


def _label(concept: dict) -> str:
    codings = concept.get("coding") or [{}]
    return concept.get("text") or codings[0].get("display") or codings[0].get("code") or "unnamed entry"


def _code(concept: dict | None) -> str:
    return ((concept or {}).get("coding") or [{}])[0].get("code", "")


def _entries(kind: str, ehr_id: str) -> tuple[list[dict], bool]:
    """The resources, and whether the EHR has more than it sent."""
    bundle = _get(kind, patient=ehr_id, _count=LIMIT)
    found = [e["resource"] for e in bundle.get("entry", []) if e.get("resource", {}).get("resourceType") == kind]
    return found, any(link.get("relation") == "next" for link in bundle.get("link", []))


def _person(ehr_id: str) -> tuple[str, str]:
    if not _ID.fullmatch(ehr_id):
        raise ClinicRuleError("A record ID has only letters, digits, dots and hyphens.")
    person = _get(f"Patient/{ehr_id}")
    name = (person.get("name") or [{}])[0]
    full = name.get("text") or " ".join([*name.get("given", []), name.get("family", "")]).strip()
    return full, person.get("birthDate", "")


def read_record(ehr_id: str) -> HealthRecord:
    name, dob = _person(ehr_id)
    conditions, more_c = _entries("Condition", ehr_id)
    medicines, more_m = _entries("MedicationRequest", ehr_id)
    allergies, more_a = _entries("AllergyIntolerance", ehr_id)

    def current(resource: dict) -> bool:
        # No status given: show it. Leaving out an allergy is worse than showing an old one.
        return (_code(resource.get("verificationStatus")) not in ("entered-in-error", "refuted")
                and _code(resource.get("clinicalStatus")) not in ("resolved", "inactive", "remission"))

    return HealthRecord(
        name=name, dob=dob,
        conditions=[_label(c.get("code", {})) for c in conditions if current(c)],
        medications=[_label(m["medicationCodeableConcept"]) if "medicationCodeableConcept" in m
                     else m.get("medicationReference", {}).get("display") or "unnamed entry"
                     for m in medicines if m.get("status", "active") in ("active", "on-hold", "unknown")],
        allergies=[_label(a.get("code", {})) for a in allergies if current(a)],
        incomplete=more_c or more_m or more_a)


def link_patient(patient_id: str, ehr_id: str) -> Patient:
    """Only if it is the same person: a wrong record is worse than none."""
    patient = get_patient(patient_id)
    if patient is None:
        raise NotFoundError("Unknown patient")
    if ehr_id:
        name, dob = _person(ehr_id)
        words = lambda text: set(re.findall(r"\w+", text.lower()))
        if dob != patient.dob or not words(name) & words(patient.name):
            raise ClinicRuleError("Not linked: the name or date of birth in that record is different.")
        if _col("patients").find_one({"ehr_id": ehr_id, "patient_id": {"$ne": patient_id}}):
            raise ClinicRuleError("Not linked: that record already belongs to another patient.")
    _col("patients").update_one({"patient_id": patient_id}, {"$set": {"ehr_id": ehr_id or None}})
    return get_patient(patient_id)


# --- Demo EHR ----------------------------------------------------------------

_DEMO = {  # the patients app.seed creates
    "demo-1": ("John", "Doe", "1995-04-10", ["Hypertension"], ["Lisinopril 10 mg daily"], ["Penicillin"]),
    "demo-2": ("Priya", "Nair", "1988-11-02", ["Type 2 diabetes"], ["Metformin 500 mg twice daily"], []),
    "demo-3": ("Alex", "Kim", "2001-06-23", [], [], ["Peanuts"]),
}


def demo_server():
    from fastapi import FastAPI, HTTPException

    demo = FastAPI(title="Demo EHR (FHIR R4)")
    active = {"coding": [{"code": "active"}]}
    column = {"Condition": 3, "MedicationRequest": 4, "AllergyIntolerance": 5}

    @demo.get("/Patient/{ehr_id}")
    def person(ehr_id: str) -> dict:
        if ehr_id not in _DEMO:
            raise HTTPException(404)
        given, family, dob, *_ = _DEMO[ehr_id]
        return {"resourceType": "Patient", "id": ehr_id, "name": [{"given": [given], "family": family}],
                "birthDate": dob}

    @demo.get("/{kind}")
    def search(kind: str, patient: str) -> dict:
        if kind not in column:
            raise HTTPException(404)
        names = _DEMO[patient][column[kind]] if patient in _DEMO else []
        if kind == "MedicationRequest":
            found = [{"status": "active", "medicationCodeableConcept": {"text": n}} for n in names]
        else:
            found = [{"clinicalStatus": active, "code": {"text": n}} for n in names]
        return {"resourceType": "Bundle", "entry": [{"resource": {"resourceType": kind, **f}} for f in found]}

    return demo


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(demo_server(), port=8090)
