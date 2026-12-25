"""
Everything that touches MongoDB, plus the deterministic appointment rules.

Two clients on purpose: the sync one serves the LangGraph pipeline (which runs
in a worker thread); the async one (helpers prefixed `a`) serves FastAPI routes
so a slow query never blocks the event loop.

The LLM never calls anything here. It only says what the patient asked for;
these functions decide what is bookable and make the change.
"""
import re
import uuid
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Any, Optional

from pymongo import AsyncMongoClient, MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError, OperationFailure

from app.config import get_settings
from app.data import (
    Appointment,
    AppointmentAction,
    AppointmentProposal,
    AppointmentStatus,
    Message,
    MessageStatus,
    Patient,
    ProposalStatus,
    RiskLevel,
    utcnow,
)

SUNDAY = 6  # date.weekday(): Monday=0 ... Sunday=6
SEARCH_DAYS = 14
NO_ID = {"_id": 0}


# --- Clients, collections, ids -----------------------------------------------

@lru_cache
def get_client() -> MongoClient:
    return MongoClient(get_settings().mongodb_uri, tz_aware=True)


@lru_cache
def get_async_client() -> AsyncMongoClient:
    return AsyncMongoClient(get_settings().mongodb_uri, tz_aware=True)


def _col(name: str):
    return get_client()[get_settings().mongodb_db_name][name]


def _acol(name: str):
    return get_async_client()[get_settings().mongodb_db_name][name]


def new_message_id() -> str:
    return f"M{uuid.uuid4().hex[:10].upper()}"


def new_appointment_id() -> str:
    return f"A{uuid.uuid4().hex[:8].upper()}"


def ensure_indexes() -> None:
    """Idempotent. Also upgrades a database created by the first version."""
    _col("patients").create_index("patient_id", unique=True)

    appointments = _col("appointments")
    appointments.create_index("appointment_id", unique=True)
    try:
        # The real double-booking guard: even two simultaneous confirmations
        # can't both get a slot. Cancelled appointments don't hold their slot.
        appointments.create_index(
            [("doctor_id", 1), ("start", 1)],
            name="one_booking_per_slot",
            unique=True,
            partialFilterExpression={"status": AppointmentStatus.BOOKED.value},
        )
    except (DuplicateKeyError, OperationFailure) as exc:
        if getattr(exc, "code", None) != 11000 and not isinstance(exc, DuplicateKeyError):
            raise
        raise RuntimeError(
            "The database has two bookings for the same slot (the old seed script "
            "created these). Reset the demo data with: python -m app.seed --reset"
        ) from exc

    messages = _col("messages")
    messages.create_index("message_id", unique=True)
    messages.create_index([("patient_id", 1), ("created_at", -1)])
    # Partial: only queue items are indexed. The first version had a full index
    # under the same name, and Mongo refuses to change an index in place.
    old = messages.index_information().get("status_1")
    if old is not None and "partialFilterExpression" not in old:
        messages.drop_index("status_1")
    messages.create_index(
        "status",
        name="status_1",
        partialFilterExpression={"status": MessageStatus.HITL_PENDING.value},
    )


# --- Patients ----------------------------------------------------------------

def get_patient(patient_id: str) -> Optional[Patient]:
    doc = _col("patients").find_one({"patient_id": patient_id}, NO_ID)
    return Patient(**doc) if doc else None


async def aget_patient(patient_id: str) -> Optional[Patient]:
    doc = await _acol("patients").find_one({"patient_id": patient_id}, NO_ID)
    return Patient(**doc) if doc else None


def upsert_patient(patient: Patient) -> None:
    _col("patients").update_one(
        {"patient_id": patient.patient_id}, {"$set": patient.model_dump()}, upsert=True
    )


# --- Messages ----------------------------------------------------------------

def _update_op(updates: dict[str, Any], new_status: Optional[MessageStatus]) -> dict:
    """The flat status and its history entry must always change together."""
    now = utcnow()
    changes = {**updates, "updated_at": now}
    op: dict[str, Any] = {"$set": changes}
    if new_status is not None:
        changes["status"] = new_status.value
        op["$push"] = {"status_history": {"status": new_status.value, "at": now}}
    return op


def insert_message(message: Message) -> None:
    _col("messages").insert_one(message.model_dump())


async def ainsert_message(message: Message) -> None:
    await _acol("messages").insert_one(message.model_dump())


def get_message(message_id: str) -> Optional[Message]:
    doc = _col("messages").find_one({"message_id": message_id}, NO_ID)
    return Message(**doc) if doc else None


async def aget_message(message_id: str) -> Optional[Message]:
    doc = await _acol("messages").find_one({"message_id": message_id}, NO_ID)
    return Message(**doc) if doc else None


async def aget_messages_for_patient(patient_id: str, limit: int = 50) -> list[Message]:
    cursor = _acol("messages").find({"patient_id": patient_id}, NO_ID)
    docs = await cursor.sort("created_at", -1).limit(limit).to_list(length=limit)
    return [Message(**d) for d in docs]


def queue_order(message: Message) -> tuple[int, datetime]:
    """Most urgent first, then longest waiting. Unknown risk counts as urgent."""
    rank = {RiskLevel.HIGH: 0, None: 0, RiskLevel.MEDIUM: 1, RiskLevel.LOW: 2}
    return rank[message.risk], message.created_at


async def aget_hitl_queue() -> list[Message]:
    cursor = _acol("messages").find({"status": MessageStatus.HITL_PENDING.value}, NO_ID)
    docs = await cursor.to_list(length=None)
    return sorted((Message(**d) for d in docs), key=queue_order)


def update_message(
    message_id: str,
    updates: dict[str, Any],
    new_status: Optional[MessageStatus] = None,
    expected_status: Optional[MessageStatus] = None,
) -> bool:
    """Returns False if the message wasn't in `expected_status` (or not found)."""
    query = {"message_id": message_id}
    if expected_status is not None:
        query["status"] = expected_status.value
    result = _col("messages").update_one(query, _update_op(updates, new_status))
    return result.matched_count == 1


async def aupdate_message(
    message_id: str,
    updates: dict[str, Any],
    new_status: Optional[MessageStatus] = None,
    expected_status: Optional[MessageStatus] = None,
) -> bool:
    query = {"message_id": message_id}
    if expected_status is not None:
        # Checked inside the write itself, so two doctors can't both succeed.
        query["status"] = expected_status.value
    result = await _acol("messages").update_one(query, _update_op(updates, new_status))
    return result.matched_count == 1


def fail_to_hitl(message_id: str, reason: str) -> bool:
    """Hand an unfinished message to the doctor. Never touches a finished one."""
    return update_message(
        message_id,
        {"hitl_reason": reason},
        new_status=MessageStatus.HITL_PENDING,
        expected_status=MessageStatus.PENDING,
    )


def recover_interrupted_messages() -> int:
    """Background work dies with the process, so at startup anything still
    PENDING was interrupted and would otherwise wait forever."""
    docs = list(_col("messages").find({"status": MessageStatus.PENDING.value}, NO_ID))
    reason = "The server restarted before automated processing finished."
    return sum(fail_to_hitl(d["message_id"], reason) for d in docs)


# --- Appointments: queries ---------------------------------------------------

def insert_appointment(appointment: Appointment) -> None:
    _col("appointments").insert_one(appointment.model_dump())


def get_appointment(appointment_id: str) -> Optional[Appointment]:
    doc = _col("appointments").find_one({"appointment_id": appointment_id}, NO_ID)
    return Appointment(**doc) if doc else None


def get_appointments_for_doctor_range(
    doctor_id: str, start: datetime, end: datetime
) -> list[Appointment]:
    cursor = _col("appointments").find(
        {
            "doctor_id": doctor_id,
            "status": AppointmentStatus.BOOKED.value,
            "start": {"$gte": start, "$lt": end},
        },
        NO_ID,
    )
    return [Appointment(**d) for d in cursor]


def get_upcoming_appointments(patient_id: str) -> list[Appointment]:
    cursor = _col("appointments").find(
        {
            "patient_id": patient_id,
            "status": AppointmentStatus.BOOKED.value,
            "start": {"$gte": utcnow()},
        },
        NO_ID,
    )
    return [Appointment(**d) for d in cursor.sort("start", 1)]


# --- Appointments: slot rules (clinic local time) ----------------------------

def slots_for_day(day: date) -> list[tuple[datetime, datetime]]:
    """Mon-Sat 09-17 without 12-13 lunch; Sunday 09-11. One-hour slots."""
    hours = [9, 10] if day.weekday() == SUNDAY else [9, 10, 11, 13, 14, 15, 16]
    starts = [datetime.combine(day, time(h), tzinfo=get_settings().tz) for h in hours]
    return [(s, s + timedelta(hours=1)) for s in starts]


def free_slots(
    doctor_id: str, earliest: datetime, search_days: int = SEARCH_DAYS
) -> list[tuple[datetime, datetime]]:
    """All open slots from `earliest` on, using one query for the whole window."""
    first_day = earliest.astimezone(get_settings().tz).date()
    days = [first_day + timedelta(days=i) for i in range(search_days)]
    slots = [s for d in days for s in slots_for_day(d) if s[0] >= earliest]
    if not slots:
        return []
    booked = {
        a.start for a in get_appointments_for_doctor_range(doctor_id, slots[0][0], slots[-1][1])
    }
    return [s for s in slots if s[0] not in booked]


def find_first_available_slot(
    doctor_id: str, earliest: datetime, search_days: int = SEARCH_DAYS
) -> Optional[tuple[datetime, datetime]]:
    return next(iter(free_slots(doctor_id, earliest, search_days)), None)


def parse_date(value: Optional[str]) -> Optional[date]:
    """LLM output is untrusted text: anything unparseable means 'not given'."""
    try:
        return date.fromisoformat((value or "").strip())
    except ValueError:
        return None


def parse_time(value: Optional[str]) -> Optional[time]:
    match = re.fullmatch(r"(\d{1,2}):(\d{2})(?::\d{2})?", (value or "").strip())
    if not match or int(match[1]) > 23 or int(match[2]) > 59:
        return None
    return time(int(match[1]), int(match[2]))


def choose_slot(
    doctor_id: str,
    preferred_date: Optional[date] = None,
    preferred_time: Optional[time] = None,
    now: Optional[datetime] = None,
) -> tuple[Optional[tuple[datetime, datetime]], bool]:
    """Best open slot for a request, and whether it is what was asked for."""
    now = now or utcnow()
    earliest = now
    date_is_past = False
    if preferred_date:
        day_start = datetime.combine(preferred_date, time(0), tzinfo=get_settings().tz)
        date_is_past = preferred_date < now.astimezone(get_settings().tz).date()
        earliest = now if date_is_past else max(now, day_start)

    slots = free_slots(doctor_id, earliest)
    if not slots:
        return None, False

    def matches(slot: tuple[datetime, datetime]) -> bool:
        return (preferred_date is None or slot[0].date() == preferred_date) and (
            preferred_time is None or slot[0].time() == preferred_time
        )

    exact = next((s for s in slots if matches(s)), None)
    if exact and not date_is_past:
        return exact, True
    if preferred_date and preferred_time and not date_is_past:
        # Nearest opening from the requested moment on, else the next one at all.
        wanted = datetime.combine(preferred_date, preferred_time, tzinfo=get_settings().tz)
        return next((s for s in slots if s[0] >= wanted), slots[0]), False
    return slots[0], preferred_date is None and preferred_time is None


def format_slot(start: datetime) -> str:
    local = start.astimezone(get_settings().tz)
    hour = local.hour % 12 or 12
    return f"{local:%A}, {local.day} {local:%B %Y} at {hour}:{local:%M %p}"


# --- Appointments: offers and confirmed changes ------------------------------

def propose_appointment_change(
    patient_id: str,
    action: AppointmentAction,
    preferred_date: Optional[date] = None,
    preferred_time: Optional[time] = None,
) -> tuple[str, Optional[AppointmentProposal]]:
    """
    Reply text plus an optional offer. The wording is fixed rather than
    LLM-written, so the reply can never claim something that didn't happen.
    """
    s = get_settings()
    upcoming = get_upcoming_appointments(patient_id)
    current = upcoming[0] if upcoming else None

    if action == AppointmentAction.VIEW:
        if not upcoming:
            return "You have no upcoming appointments. Would you like to book one?", None
        times = "; ".join(format_slot(a.start) for a in upcoming)
        return f"Your upcoming appointments with {s.doctor_name}: {times}.", None

    if action == AppointmentAction.CANCEL:
        if current is None:
            return "I couldn't find an upcoming appointment to cancel.", None
        on_date = [a for a in upcoming if a.start.astimezone(s.tz).date() == preferred_date]
        target = on_date[0] if on_date else current
        return (
            f"You have an appointment with {s.doctor_name} on {format_slot(target.start)}. "
            "It is still booked. Please confirm below if you want to cancel it.",
            AppointmentProposal(
                action=action, appointment_id=target.appointment_id, current_start=target.start
            ),
        )

    # Nothing to move, so treat a reschedule as a new booking.
    if action == AppointmentAction.RESCHEDULE and current is None:
        action = AppointmentAction.BOOK

    slot, as_requested = choose_slot(s.doctor_id, preferred_date, preferred_time)
    if slot is None:
        return (
            f"Sorry, there are no open appointments with {s.doctor_name} in the "
            f"{SEARCH_DAYS} days from the date you asked about. Please try another date.",
            None,
        )
    offer = (
        f"{format_slot(slot[0])} is available with {s.doctor_name}."
        if as_requested
        else f"The time you asked for isn't available. The next opening with "
        f"{s.doctor_name} is {format_slot(slot[0])}."
    )
    if action == AppointmentAction.RESCHEDULE:
        return (
            f"{offer} Your current appointment is on {format_slot(current.start)}. "
            "Please confirm below to move it.",
            AppointmentProposal(
                action=action, appointment_id=current.appointment_id,
                current_start=current.start, start=slot[0], end=slot[1],
            ),
        )
    note = f" You also have an appointment on {format_slot(current.start)}." if current else ""
    return (
        f"{offer} It isn't booked yet. Please confirm below to book it.{note}",
        AppointmentProposal(action=action, start=slot[0], end=slot[1]),
    )


def _apply_proposal(patient_id: str, p: AppointmentProposal) -> tuple[bool, str]:
    """Make the change. The database, not an earlier read, has the final say."""
    s = get_settings()
    stale = "That appointment has changed since this offer. Please send a new request."
    if p.start is not None and p.start <= utcnow():
        return False, "That time has already passed. Please send a new request."
    if p.current_start is not None and p.current_start <= utcnow():
        return False, stale
    try:
        if p.action == AppointmentAction.BOOK:
            insert_appointment(Appointment(
                appointment_id=new_appointment_id(), patient_id=patient_id,
                doctor_id=s.doctor_id, start=p.start, end=p.end,
            ))
            return True, f"Booked: {format_slot(p.start)} with {s.doctor_name}."

        current = {
            "appointment_id": p.appointment_id, "patient_id": patient_id,
            "status": AppointmentStatus.BOOKED.value, "start": p.current_start,
        }
        if p.action == AppointmentAction.RESCHEDULE:
            changes = {"start": p.start, "end": p.end}
            done = f"Moved: your appointment is now {format_slot(p.start)} with {s.doctor_name}."
        else:
            changes = {"status": AppointmentStatus.CANCELLED.value}
            done = f"Cancelled: your appointment on {format_slot(p.current_start)}."
        matched = _col("appointments").update_one(current, {"$set": changes}).matched_count
        return (True, done) if matched else (False, stale)
    except DuplicateKeyError:
        return False, "Sorry, that time was just taken. Please send a new request."


def answer_proposal(message_id: str, patient_id: str, accept: bool) -> Optional[Message]:
    """
    Apply or decline an offer. Returns None if there is no open offer (already
    answered, not this patient's, or not approved by the doctor yet).
    """
    claimed = ProposalStatus.CONFIRMED if accept else ProposalStatus.DECLINED
    # Claim first, so a double click can't make the change twice.
    before = _col("messages").find_one_and_update(
        {
            "message_id": message_id,
            "patient_id": patient_id,
            "status": {"$in": [MessageStatus.AUTO_SENT.value, MessageStatus.HITL_RESOLVED.value]},
            "proposal.status": ProposalStatus.PENDING.value,
        },
        {"$set": {"proposal.status": claimed.value, "updated_at": utcnow()}},
        projection=NO_ID,
        return_document=ReturnDocument.BEFORE,
    )
    if before is None:
        return None
    if accept:
        try:
            ok, outcome = _apply_proposal(patient_id, Message(**before).proposal)
        except Exception:
            update_message(message_id, {
                "proposal.status": ProposalStatus.FAILED.value,
                "proposal.outcome": "Something went wrong. Please send a new request.",
            })
            raise
        status = ProposalStatus.CONFIRMED if ok else ProposalStatus.FAILED
    else:
        status, outcome = ProposalStatus.DECLINED, "No changes were made."
    update_message(message_id, {"proposal.status": status.value, "proposal.outcome": outcome})
    return get_message(message_id)
