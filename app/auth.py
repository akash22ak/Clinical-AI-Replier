"""
Logins, sessions, accounts and the activity log.

The API takes the clinic, the role and the patient or doctor ID from the login,
never from the request. Passwords and session tokens are stored only as hashes.
"""
import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta
from functools import lru_cache
from threading import BoundedSemaphore
from typing import Optional

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.clinic import ClinicRuleError, NotFoundError, get_doctor, list_departments, list_doctors, update_doctor
from app.config import get_settings
from app.data import (
    Account,
    AccountIn,
    AccountList,
    Activity,
    DoctorIn,
    NewPassword,
    PasswordIn,
    PatientIn,
    Person,
    Profile,
    ProfileIn,
    RegisterIn,
    Role,
    Session,
    User,
    utcnow,
)
from app.functions import (
    NO_ID,
    _col,
    _shared,
    add_patient,
    current_clinic,
    delete_patient,
    get_patient,
    list_clinics,
    list_patients,
    set_patient_details,
    use_clinic,
)

MAX_ATTEMPTS, LOCKED_FOR = 5, timedelta(minutes=15)
MIN_PASSWORD = 8


class NotSignedIn(Exception):
    pass


class TooManyAttempts(Exception):
    pass


# --- Passwords ---------------------------------------------------------------

COST = 2**15  # about 0.1 s and 32 MB per guess
_hashing = BoundedSemaphore(4)  # many logins at once must not use up the memory


def _scrypt(password: str, salt: bytes, cost: int) -> bytes:
    with _hashing:
        return hashlib.scrypt(password.encode(), salt=salt, n=cost, r=8, p=1, maxmem=2**26)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    parts = (base64.b64encode(b).decode() for b in (salt, _scrypt(password, salt, COST)))
    return "$".join(["scrypt", str(COST), *parts])


def _matches(password: str, stored: str) -> bool:
    _, cost, salt, expected = stored.split("$")
    found = _scrypt(password, base64.b64decode(salt), int(cost))
    return hmac.compare_digest(found, base64.b64decode(expected))


@lru_cache
def _nobody() -> str:
    """Checked for unknown usernames, so they take as long as known ones."""
    return hash_password(secrets.token_hex())


def _check_new(username: str, password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise ClinicRuleError(f"Please use at least {MIN_PASSWORD} characters for the password.")
    if username in password.lower():
        raise ClinicRuleError("The password must not contain the username.")


def _count_attempt(key: str, limit: int, period: timedelta) -> int:
    """Counted before the password is checked, so guessing in parallel doesn't help."""
    now, attempts = utcnow(), _shared("login_attempts")
    attempts.delete_one({"username": key, "until": {"$lt": now}})
    change = {"$inc": {"count": 1}, "$setOnInsert": {"until": now + period}}
    try:
        doc = attempts.find_one_and_update(
            {"username": key}, change, upsert=True, return_document=ReturnDocument.AFTER)
    except DuplicateKeyError:  # two first attempts at the same moment
        doc = attempts.find_one_and_update({"username": key}, change, return_document=ReturnDocument.AFTER)
    if doc and doc["count"] > limit:
        minutes = max(int((doc["until"] - now).total_seconds() // 60) + 1, 1)
        raise TooManyAttempts(f"Too many attempts. Please try again in {minutes} minutes.")
    return doc["count"] if doc else 1


# --- Sessions ----------------------------------------------------------------

def _user(username: str) -> Optional[User]:
    doc = _shared("users").find_one({"username": username}, NO_ID)
    return User(**doc) if doc else None


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _clinic_name(clinic_id: str) -> str:
    return next((c.name for c in list_clinics() if c.clinic_id == clinic_id), clinic_id)


def _start_session(user: User) -> Session:
    token = secrets.token_urlsafe(32)
    now = utcnow()
    _shared("sessions").insert_one({
        "token_hash": _token_hash(token), "username": user.username,
        "expires_at": now + timedelta(hours=get_settings().session_hours)})
    _shared("users").update_one({"username": user.username}, {"$set": {"last_login_at": now}})
    return Session(token=token, user=Account(**user.model_dump()), clinic_name=_clinic_name(user.clinic_id))


def login(username: str, password: str) -> Session:
    username = username.strip().lower()
    tries = _count_attempt(username, MAX_ATTEMPTS, LOCKED_FOR)
    user = _user(username)
    correct = _matches(password, user.password_hash if user else _nobody())
    ok = bool(user and user.active and correct)
    if user:
        with use_clinic(user.clinic_id):
            record(user, "signed in", ok=ok)
            if not ok and tries == MAX_ATTEMPTS:
                record(user, "was locked out", ok=False)
    if not ok:
        raise NotSignedIn("Wrong username or password.")
    _shared("login_attempts").delete_one({"username": username})
    return _start_session(user)


def find_session(token: str) -> Optional[Account]:
    doc = _shared("sessions").find_one({"token_hash": _token_hash(token), "expires_at": {"$gt": utcnow()}})
    user = _user(doc["username"]) if doc else None
    return Account(**user.model_dump()) if user and user.active else None


def resume(account: Account, token: str) -> Session:
    """The same session again, after the page was reloaded."""
    return Session(token=token, user=account, clinic_name=_clinic_name(account.clinic_id))


def logout(token: str) -> None:
    _shared("sessions").delete_one({"token_hash": _token_hash(token)})


def _set_password(username: str, password: str, must_change: bool, keep_token: str = "") -> None:
    """Also signs the person out everywhere else."""
    _shared("users").update_one({"username": username}, {"$set": {
        "password_hash": hash_password(password), "must_change_password": must_change, "demo": False}})
    _shared("sessions").delete_many({"username": username, "token_hash": {"$ne": _token_hash(keep_token)}})


def change_password(account: Account, payload: PasswordIn, token: str) -> None:
    _count_attempt(account.username, MAX_ATTEMPTS, LOCKED_FOR)
    if not _matches(payload.old_password, _user(account.username).password_hash):
        raise ClinicRuleError("The current password is wrong.")
    _shared("login_attempts").delete_one({"username": account.username})
    if payload.new_password == payload.old_password:
        raise ClinicRuleError("Please choose a different password.")
    _check_new(account.username, payload.new_password)
    _set_password(account.username, payload.new_password, must_change=False, keep_token=token)


# --- Profile -----------------------------------------------------------------

def get_profile(account: Account) -> Profile:
    if account.role == Role.PATIENT:
        p = get_patient(account.person_id)
        return Profile(name=p.name, email=p.email, phone=p.phone, dob=p.dob)
    if account.role == Role.DOCTOR:
        d = get_doctor(account.person_id)
        department = next((x.name for x in list_departments() if x.department_id == d.department_id), "")
        return Profile(name=d.name, about=d.profile, department_name=department)
    return Profile(name=account.name)


def save_profile(account: Account, payload: ProfileIn) -> Account:
    name = payload.name
    if account.role == Role.PATIENT:
        set_patient_details(account.person_id, name, payload.email, payload.phone)
    elif account.role == Role.DOCTOR:
        department_id = get_doctor(account.person_id).department_id
        name = update_doctor(
            account.person_id, DoctorIn(name=name, department_id=department_id, profile=payload.about)).name
    _shared("users").update_one({"username": account.username}, {"$set": {"name": name}})
    return account.model_copy(update={"name": name})


def doctor_renamed(doctor_id: str, name: str) -> None:
    """The login keeps its own copy of the name, for the top of the page and the activity log."""
    _shared("users").update_one(
        {"clinic_id": current_clinic(), "role": Role.DOCTOR.value, "person_id": doctor_id}, {"$set": {"name": name}})


# --- Accounts ----------------------------------------------------------------

def _insert_user(user: User) -> None:
    try:
        _shared("users").insert_one(user.model_dump(mode="json", exclude_none=True))
    except DuplicateKeyError:
        taken = _user(user.username) is not None
        raise ClinicRuleError("This username is taken." if taken else "This person already has a login.") from None


def register(payload: RegisterIn) -> Session:
    """
    Always a new patient. A name and a date of birth don't prove who somebody
    is, so an existing patient gets a login from the clinic instead.
    """
    if not get_settings().allow_registration:
        raise ClinicRuleError("Please ask the clinic for a login.")
    if payload.clinic_id not in {c.clinic_id for c in list_clinics()}:
        raise NotFoundError("Unknown clinic")
    _count_attempt(f"register:{payload.clinic_id}", 30, timedelta(hours=1))
    _check_new(payload.username, payload.password)
    if _user(payload.username):
        raise ClinicRuleError("This username is taken.")
    with use_clinic(payload.clinic_id):
        patient = add_patient(PatientIn(name=payload.name, dob=payload.dob))
        user = User(username=payload.username, name=patient.name, role=Role.PATIENT, clinic_id=payload.clinic_id,
                    person_id=patient.patient_id, password_hash=hash_password(payload.password))
        try:
            _insert_user(user)
        except ClinicRuleError:
            delete_patient(patient.patient_id)
            raise
        record(user, "registered", patient.patient_id)
    return _start_session(user)


def create_account(payload: AccountIn) -> NewPassword:
    if payload.role == Role.ADMIN:
        person_id, name = None, payload.name
        if not name:
            raise ClinicRuleError("Please enter the name of the admin.")
    elif payload.role == Role.DOCTOR:
        person_id, name = payload.person_id, get_doctor(payload.person_id or "").name
    else:
        patient = get_patient(payload.person_id or "")
        if patient is None:
            raise NotFoundError("Unknown patient")
        person_id, name = patient.patient_id, patient.name
    password = secrets.token_urlsafe(9)
    _insert_user(User(username=payload.username, name=name, role=payload.role, clinic_id=current_clinic(),
                      person_id=person_id, must_change_password=True, password_hash=hash_password(password)))
    return NewPassword(username=payload.username, password=password)


def _own_user(username: str) -> User:
    """Admins manage only the logins of their own clinic."""
    user = _user(username)
    if user is None or user.clinic_id != current_clinic():
        raise NotFoundError("Unknown login")
    return user


def reset_password(admin: Account, username: str) -> NewPassword:
    _own_user(username)
    if username == admin.username:  # it would sign them out before they can read it
        raise ClinicRuleError("To change your own password, use the profile menu.")
    password = secrets.token_urlsafe(9)
    _set_password(username, password, must_change=True)
    _shared("login_attempts").delete_one({"username": username})
    return NewPassword(username=username, password=password)


def set_account_active(admin: Account, username: str, active: bool) -> Account:
    user = _own_user(username)
    if username == admin.username:
        raise ClinicRuleError("You can't switch off your own login.")
    _shared("users").update_one({"username": username}, {"$set": {"active": active}})
    if not active:
        _shared("sessions").delete_many({"username": username})
    return Account(**{**user.model_dump(), "active": active})


def list_accounts() -> AccountList:
    docs = _shared("users").find({"clinic_id": current_clinic()}, NO_ID).sort([("role", 1), ("username", 1)])
    accounts = [Account(**d) for d in docs]
    have = {a.person_id for a in accounts}
    people = [Person(role=Role.DOCTOR, person_id=d.doctor_id, name=d.name) for d in list_doctors()]
    people += [Person(role=Role.PATIENT, person_id=p.patient_id, name=p.name) for p in list_patients()]
    return AccountList(accounts=accounts, without_login=[p for p in people if p.person_id not in have])


def ensure_demo_accounts(accounts: list[Account], password: str, renew: bool) -> list[str]:
    """For app.seed. Returns the usernames that now have this password."""
    if password:
        for a in accounts:
            _check_new(a.username, password)
    hashed, done = hash_password(password or secrets.token_hex()), []
    for a in accounts:
        old = _user(a.username)
        if old is None:
            _insert_user(User(**a.model_dump(), password_hash=hashed))
        elif renew and old.demo and old.clinic_id == a.clinic_id:
            _shared("users").update_one({"username": a.username}, {"$set": {"password_hash": hashed}})
            _shared("sessions").delete_many({"username": a.username})
        else:
            continue
        done.append(a.username)
    return done


# --- Activity log ------------------------------------------------------------

def record(user: Account, action: str, target: str = "", ok: bool = True) -> None:
    """Who did what, and to which record. Never what a message says."""
    _col("activity").insert_one(Activity(
        username=user.username, name=user.name, role=user.role, action=action, target=target, ok=ok).model_dump())


def list_activity(limit: int = 200) -> list[Activity]:
    return [Activity(**d) for d in _col("activity").find({}, NO_ID).sort("at", -1).limit(limit)]
