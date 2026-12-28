"""
The clinic itself: departments, doctors, leave, doctor routing and
appointments. All of it is plain, deterministic code over MongoDB.

The LLM never calls anything here. It only says what the patient asked for;
these functions decide which doctor fits, what is bookable, and make the change.
"""
import difflib
import re
from collections import Counter
from datetime import date, datetime, time, timedelta
from typing import Iterable, NamedTuple, Optional

from pydantic import BaseModel, Field
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.config import get_settings
from app.data import (
    Appointment,
    AppointmentAction,
    AppointmentEvent,
    AppointmentProposal,
    AppointmentStatus,
    AssignIn,
    Audience,
    Department,
    DepartmentIn,
    Doctor,
    DoctorAppointmentView,
    DoctorIn,
    DoctorPublicView,
    DoctorRespondIn,
    EscalateIn,
    FollowUp,
    Message,
    MessageStatus,
    OPTIONAL_REVIEW,
    OfferOption,
    Priority,
    ProposalStatus,
    QueueItem,
    RejectIn,
    ReviewAction,
    ReviewEvent,
    ReviewRules,
    RiskLevel,
    Sender,
    TimeOff,
    TimeOffIn,
    format_slot,
    utcnow,
)
from app.functions import (
    NO_ID,
    _col,
    get_message,
    get_patient,
    new_appointment_id,
    new_time_off_id,
    update_message,
)

SEARCH_DAYS = 14
MAX_OPTIONS = 3
APPOINTMENT_LENGTH = timedelta(hours=1)
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# The clinic's hours change with the season: one list of (start, end) per day,
# Monday first. Every doctor works them; only leave differs. Whole hours only:
# appointments last one hour, so all slots line up and a unique index on the
# start time rules out any overlap. This is the only place to change them.
class Season(NamedTuple):
    name: str
    months: str
    week: list[list[tuple[int, int]]]


SUMMER = Season("Summer", "April to September", [[(8, 12), (13, 17)]] * 6 + [[(9, 11)]])
WINTER = Season("Winter", "October to March", [[(9, 13), (14, 18)]] * 6 + [[(10, 12)]])


def season_on(day: date) -> Season:
    return SUMMER if 4 <= day.month <= 9 else WINTER


Slot = tuple[datetime, datetime]


class NotFoundError(LookupError):
    """The API answers 404."""


class ClinicRuleError(ValueError):
    """A valid request the clinic's rules don't allow. The API answers 409."""


class ForbiddenError(PermissionError):
    """Not this doctor's to do. The API answers 403."""


# --- Departments -------------------------------------------------------------

def list_departments() -> list[Department]:
    # The default first, then by name.
    docs = _col("departments").find({}, NO_ID)
    return sorted((Department(**d) for d in docs), key=lambda d: (not d.is_default, d.name))


def add_department(payload: DepartmentIn) -> Department:
    departments = list_departments()
    if any(d.name.lower() == payload.name.lower() for d in departments):
        raise ClinicRuleError(f"{payload.name} already exists.")
    slug = re.sub(r"[^a-z0-9]+", "-", payload.name.lower()).strip("-")
    department = Department(
        department_id=slug or f"department-{len(departments) + 1}",
        is_default=not departments, **payload.model_dump(),
    )
    try:
        _col("departments").insert_one(department.model_dump())
    except DuplicateKeyError as exc:
        raise ClinicRuleError(f"A department like {payload.name} already exists.") from exc
    return department


def match_department(text: str, departments: list[Department]) -> Optional[str]:
    """The one department whose everyday words appear in the text, if exactly one."""
    hits = []
    for d in departments:
        words = "|".join(re.escape(w) for w in [d.name, *d.keywords])
        if re.search(rf"\b(?:{words})s?\b", text, re.IGNORECASE):
            hits.append(d.department_id)
    return hits[0] if len(hits) == 1 else None


def resolve_department(keyword_match: Optional[str], llm_value: str) -> Optional[str]:
    """
    Which department the patient needs, or None for "no particular one".
    LLM output is checked against the real list. The default department from the
    LLM also means None: small models answer that when nothing was said, and it
    must not override the patient's usual doctor.
    """
    if keyword_match:
        return keyword_match
    value = llm_value.strip().lower()
    for d in list_departments():
        if value in (d.department_id, d.name.lower()):
            return None if d.is_default else d.department_id
    return None


# --- Doctors -----------------------------------------------------------------

def list_doctors(include_inactive: bool = False) -> list[Doctor]:
    query = {} if include_inactive else {"active": True}
    return [Doctor(**d) for d in _col("doctors").find(query, NO_ID).sort("doctor_id", 1)]


def get_doctor(doctor_id: str) -> Doctor:
    doc = _col("doctors").find_one({"doctor_id": doctor_id}, NO_ID)
    if doc is None:
        raise NotFoundError(f"Unknown doctor_id {doctor_id}")
    return Doctor(**doc)


def active_doctor(doctor_id: str) -> Doctor:
    doctor = get_doctor(doctor_id)
    if not doctor.active:
        raise ForbiddenError(f"{doctor.name} is not active.")
    return doctor


def _checked_doctor_fields(payload: DoctorIn, doctor_id: Optional[str] = None) -> dict:
    if payload.department_id not in {d.department_id for d in list_departments()}:
        raise NotFoundError(f"Unknown department_id {payload.department_id}")
    bare = re.sub(r"^(dr|doctor)\b\.?\s*", "", payload.name, flags=re.IGNORECASE).strip()
    if not bare:
        raise ClinicRuleError("Please enter the doctor's name.")
    name = f"Dr. {bare}"
    if any(d.name.lower() == name.lower() and d.doctor_id != doctor_id for d in list_doctors()):
        # Patients pick doctors by name, so two identical ones can't be told apart.
        raise ClinicRuleError(f"{name} already works here.")
    return {"name": name, "department_id": payload.department_id, "profile": payload.profile}


def add_doctor(payload: DoctorIn) -> Doctor:
    fields = _checked_doctor_fields(payload)
    for _ in range(5):  # two people adding at once would pick the same number
        numbers = [int(m[1]) for d in list_doctors(include_inactive=True)
                   if (m := re.fullmatch(r"D(\d+)", d.doctor_id))]
        doctor = Doctor(doctor_id=f"D{max(numbers, default=0) + 1:03d}", **fields)
        try:
            _col("doctors").insert_one(doctor.model_dump(mode="json"))
            return doctor
        except DuplicateKeyError:
            continue
    raise ClinicRuleError("Could not add the doctor. Please try again.")


def _set_doctor(doctor_id: str, fields: dict) -> Doctor:
    if not _col("doctors").update_one({"doctor_id": doctor_id}, {"$set": fields}).matched_count:
        raise NotFoundError(f"Unknown doctor_id {doctor_id}")
    return get_doctor(doctor_id)


def update_doctor(doctor_id: str, payload: DoctorIn) -> Doctor:
    return _set_doctor(doctor_id, _checked_doctor_fields(payload, doctor_id))


def set_doctor_active(doctor_id: str, active: bool) -> Doctor:
    """Doctors are never deleted: old messages and appointments refer to them."""
    doctor = get_doctor(doctor_id)
    if not active and [d.doctor_id for d in list_doctors()] == [doctor_id]:
        raise ClinicRuleError("The clinic needs at least one active doctor.")
    changed = _set_doctor(doctor_id, {"active": active})
    if not active:
        # Hand over their waiting messages, or nobody might ever open them.
        waiting = _col("messages").find(
            {"status": MessageStatus.HITL_PENDING.value, "assigned_doctor_id": doctor_id}, NO_ID)
        for doc in list(waiting):
            new = assign_doctor(doc["patient_id"], [], doc.get("department_id") or doctor.department_id)
            update_message(
                doc["message_id"], assignment_fields(new), expected_status=MessageStatus.HITL_PENDING,
                event=ReviewEvent(action=ReviewAction.ASSIGN, by_name="The system", note=f"{doctor.name} is not active",
                                  to_name=new.name if new else None))
    return changed


def add_time_off(doctor_id: str, payload: TimeOffIn) -> Doctor:
    if payload.end_date < _today():
        raise ClinicRuleError("That leave is already over.")
    leave = TimeOff(time_off_id=new_time_off_id(), **payload.model_dump())
    result = _col("doctors").update_one(
        {"doctor_id": doctor_id}, {"$push": {"time_off": leave.model_dump(mode="json")}})
    if not result.matched_count:
        raise NotFoundError(f"Unknown doctor_id {doctor_id}")
    return get_doctor(doctor_id)


def delete_time_off(doctor_id: str, time_off_id: str) -> Doctor:
    result = _col("doctors").update_one(
        {"doctor_id": doctor_id, "time_off.time_off_id": time_off_id},
        {"$pull": {"time_off": {"time_off_id": time_off_id}}})
    if not result.matched_count:
        raise NotFoundError("That leave no longer exists.")
    return get_doctor(doctor_id)


# --- Showing doctors ---------------------------------------------------------

def _hour(h: int) -> str:
    return f"{h % 12 or 12} {'AM' if h % 24 < 12 else 'PM'}"


def _today() -> date:
    return utcnow().astimezone(get_settings().tz).date()


def season_hours(season: Season) -> str:
    """e.g. "Monday-Saturday 9 AM-1 PM, 2 PM-6 PM; Sunday 10 AM-12 PM"."""
    groups: list[list] = []  # [first day, last day, periods], merging equal neighbours
    for day, periods in enumerate(season.week):
        if groups and groups[-1][2] == periods:
            groups[-1][1] = day
        else:
            groups.append([day, day, periods])
    return "; ".join(
        f"{DAY_NAMES[a]}{'' if a == b else '-' + DAY_NAMES[b]} "
        + ", ".join(f"{_hour(start)}-{_hour(end)}" for start, end in periods)
        for a, b, periods in groups if periods)


def _lunch(season: Season) -> str:
    (_, start), (end, _) = season.week[0]
    return f"Lunch break {_hour(start)}-{_hour(end)}, not on Sunday."


_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]


def _season_asked(question: str) -> Optional[tuple[str, Season]]:
    """("June", SUMMER) if the question is only about that month or season."""
    if re.search(r"\b(now|today|tomorrow|current(ly)?|this\s+week)\b", question, re.IGNORECASE):
        return None
    found = {}
    for number, month in enumerate(_MONTHS, 1):
        # "May I come in?" isn't about the month.
        before = r"(?:in|during|from|until|till|by|for|of|next|this)\s+" if month == "may" else ""
        if re.search(rf"\b{before}{month}\b", question, re.IGNORECASE):
            found[month.capitalize()] = season_on(date(2000, number, 1))
    for season in (SUMMER, WINTER):
        if re.search(rf"\b{season.name}\b", question, re.IGNORECASE):
            found[season.name.lower()] = season
    return next(iter(found.items())) if len({s.name for s in found.values()}) == 1 else None


def clinic_timings(today: Optional[date] = None, question: str = "") -> str:
    """
    Written from the hours above, so replies can't disagree with the bookings.
    The current season comes first and is marked, so a small model picks it. If
    the question names a month, code picks the season and only that is given.
    """
    now = season_on(today or _today())
    other = SUMMER if now is WINTER else WINTER
    if asked := _season_asked(question):
        when, season = asked
        return "\n".join([
            f"Timings in {when} ({season.name.lower()} timings, {season.months}): "
            f"{season_hours(season)}. {_lunch(season)}",
            f"This is the full answer to a question about the timings in {when}.",
            "The clinic is closed at all other times. All doctors work these hours, except on leave.",
        ])
    return "\n".join([
        f"Current timings ({now.name.lower()}, {now.months}): {season_hours(now)}. {_lunch(now)}",
        f"Not current. Only for dates in {other.name.lower()} ({other.months}): {season_hours(other)}. {_lunch(other)}",
        "Give the current timings unless the patient asks about another time of the year.",
        "The clinic is closed at all other times. All doctors work these hours, except on leave.",
    ])


def public_doctors() -> list[DoctorPublicView]:
    names = {d.department_id: d.name for d in list_departments()}
    now = season_on(_today())
    hours = f"{season_hours(now)} ({now.name.lower()} timings, {now.months})"
    return [
        DoctorPublicView(
            doctor_id=d.doctor_id, name=d.name, department_id=d.department_id,
            department_name=names.get(d.department_id, ""), profile=d.profile,
            hours=hours,
        )
        for d in list_doctors()
    ]


def clinic_directory() -> str:
    """Live facts for the reply writer. In the document index they would go stale."""
    today = _today()
    away = {  # dates only: the reason is private to the doctor
        d.doctor_id: "".join(f" On leave {t.start_date} to {t.end_date}."
                             for t in d.time_off if t.end_date >= today)
        for d in list_doctors()
    }
    doctors = public_doctors()
    lines = [f"All doctors currently work {season_hours(season_on(today))}, except on leave."]
    for dep in list_departments():
        lines.append(f"{dep.name}: {dep.description}".rstrip(": "))
        lines += [f"- {d.name}. {d.profile}{away.get(d.doctor_id, '')}".rstrip()
                  for d in doctors if d.department_id == dep.department_id]
    return "\n".join(lines)


# --- Which doctor did the patient name? --------------------------------------

class DoctorMentions(BaseModel):
    doctor_ids: list[str] = Field(default_factory=list)
    unknown: bool = False  # named a doctor who doesn't work here
    # (start, end, label): doctor names are not private, so masking keeps them.
    spans: list[tuple[int, int, str]] = Field(default_factory=list)


_NOT_NAMES = {d.lower() for d in DAY_NAMES} | {"today", "tomorrow", "please", "appointment"}


def find_doctor_mentions(text: str, doctors: list[Doctor]) -> DoctorMentions:
    """
    Found by code on the original text: masking would turn "Dr. Rao" into
    <PERSON>, so the LLM alone could never tell which doctor was meant.
    A bare surname doesn't count, because it may be the patient's own.
    """
    names = {d.doctor_id: d.name.removeprefix("Dr. ").lower().split() for d in doctors}

    def with_last(word: str) -> list[str]:
        return [i for i, n in names.items() if n[-1] == word]

    def close(word: str, options: Iterable[str]) -> Optional[str]:
        # Forgives a typo ("Sharmaa") but not a different name ("Mehra"/"Mehta").
        return next(iter(difflib.get_close_matches(word, set(options), 1, 0.85)), None)

    def label(ids: list[str], fallback: str) -> str:
        if len(ids) == 1:
            return f"Dr. {next(d.name for d in doctors if d.doctor_id == ids[0]).removeprefix('Dr. ')} ({ids[0]})"
        return f"{fallback} ({' or '.join(ids)})"

    result = DoctorMentions()

    def add(start: int, end: int, ids: list[str]) -> None:
        if any(start < e and s < end for s, e, _ in result.spans):
            return
        result.spans.append((start, end, label(ids, text[start:end])))
        result.doctor_ids += [i for i in ids if i not in result.doctor_ids]

    # "Anil Sharma", with or without "Dr."
    for doctor_id, parts in names.items():
        if len(parts) > 1:
            pattern = r"\b(?:(?:dr|doctor)\b\.?\s*)?" + r"\s+".join(map(re.escape, parts)) + r"\b"
            for m in re.finditer(pattern, text, re.IGNORECASE):
                add(m.start(), m.end(), [doctor_id])

    # "Dr. Sharma", "doctor anil", "Dr Anil Sharmaa"
    word = r"[^\W\d_]+"
    titled = rf"\b(dr|doctor)\b\.?\s*({word})(?:\s+(?=({word})))?"
    for m in re.finditer(titled, text, re.IGNORECASE):
        first, following = m[2].lower(), m[3] or ""
        if any(s <= m.start() < e for s, e, _ in result.spans):
            continue
        ids, end = with_last(first), m.end(2)
        if not ids:
            same_first = {i: n for i, n in names.items() if n[0] == first}
            last = close(following.lower(), [n[-1] for n in same_first.values()])
            if last:
                ids, end = [i for i, n in same_first.items() if n[-1] == last], m.end(3)
            elif not following[:1].isupper() or following.lower() in _NOT_NAMES:
                ids = list(same_first)  # but "Dr. Anil Kumar" is somebody else
        if not ids and (last := close(first, [n[-1] for n in names.values()])):
            ids = with_last(last)
        if ids:
            add(m.start(), end, ids)
        elif m[1].lower() == "dr" and m[2][0].isupper() and first not in _NOT_NAMES:
            result.unknown = True

    # "Sharma sir", "Rao madam"
    for m in re.finditer(rf"\b({word})\s+(?:sir|madam|ma'am)\b", text, re.IGNORECASE):
        if ids := with_last(m[1].lower()):
            add(m.start(), m.end(), ids)

    result.spans.sort()
    return result


# --- Doctor routing ----------------------------------------------------------

def _usual_doctor_id(patient_id: str) -> Optional[str]:
    doc = _col("appointments").find_one(
        {"patient_id": patient_id, "status": AppointmentStatus.BOOKED.value}, NO_ID,
        sort=[("start", -1)])
    return doc["doctor_id"] if doc else None


def candidate_doctors(
    patient_id: str, mentioned_ids: list[str], department_id: Optional[str]
) -> list[Doctor]:
    """
    Doctors who fit a request, best first. The first rule that applies wins:
    named doctor, needed department, saved preference, usual doctor, default department.
    """
    doctors = list_doctors()
    departments = list_departments()
    patient = get_patient(patient_id)
    preferred = patient.preferred_doctor_id if patient else None
    usual = _usual_doctor_id(patient_id)

    def by_id(*ids: Optional[str]) -> list[Doctor]:
        return [d for d in doctors if d.doctor_id in ids]

    def in_department(dep: Optional[str]) -> list[Doctor]:
        found = [d for d in doctors if d.department_id == dep]
        rank = {preferred: 0, usual: 1}
        return sorted(found, key=lambda d: rank.get(d.doctor_id, 2))

    default = next((d.department_id for d in departments if d.is_default), None)
    return (
        by_id(*mentioned_ids)
        or in_department(department_id)
        or by_id(preferred)
        or in_department(patient.preferred_department_id if patient else None)
        or by_id(usual)
        or in_department(default)
        or doctors
    )


def on_leave(doctor: Doctor, day: date) -> bool:
    return any(t.start_date <= day <= t.end_date for t in doctor.time_off)


def assign_doctor(
    patient_id: str, mentioned_ids: list[str], department_id: Optional[str]
) -> Optional[Doctor]:
    """Whose queue a message joins. None (no doctors at all) means everyone's."""
    pool = candidate_doctors(patient_id, mentioned_ids, department_id)
    if not pool:
        return None
    today = _today()
    everyone = list_doctors()
    colleagues = [d for d in everyone if d.department_id == pool[0].department_id]
    # Someone away can't answer today: try colleagues, then anyone, before giving up.
    here = next((g for group in (pool, colleagues, everyone)
                 if (g := [d for d in group if not on_leave(d, today)])), pool)

    patient = get_patient(patient_id)
    for known in (patient.preferred_doctor_id if patient else None, _usual_doctor_id(patient_id)):
        if match := [d for d in here if d.doctor_id == known]:
            return match[0]
    waiting = Counter(
        m.get("assigned_doctor_id")
        for m in _col("messages").find({"status": MessageStatus.HITL_PENDING.value}, NO_ID))
    return min(here, key=lambda d: (waiting[d.doctor_id], d.doctor_id))


def assignment_fields(doctor: Optional[Doctor]) -> dict:
    return {
        "assigned_doctor_id": doctor.doctor_id if doctor else None,
        "assigned_doctor_name": doctor.name if doctor else None,
    }


# --- Review rules and priority queue -----------------------------------------

_RULES_KEY = {"key": "review_rules"}
RESOLVED = "That message was already resolved."


def get_review_rules() -> ReviewRules:
    doc = _col("settings").find_one(_RULES_KEY, NO_ID)
    return ReviewRules(**doc["value"]) if doc else ReviewRules()


def save_review_rules(rules: ReviewRules) -> ReviewRules:
    _col("settings").update_one(_RULES_KEY, {"$set": {"value": rules.model_dump(mode="json")}}, upsert=True)
    return rules


def priority_of(message: Message) -> Priority:
    if message.escalated or message.risk in (RiskLevel.HIGH, None):  # None: never assessed
        return Priority.URGENT
    # Nobody knows what is in a file until a doctor opens it.
    if message.risk == RiskLevel.MEDIUM or message.intent not in OPTIONAL_REVIEW or message.attachments:
        return Priority.SOON
    return Priority.ROUTINE


def add_clinic_time(start: datetime, minutes: int) -> datetime:
    """Counts opening hours only, or every message from the evening is overdue by the morning."""
    tz, left = get_settings().tz, timedelta(minutes=minutes)
    start = start.astimezone(tz)
    day = start.date()
    while True:
        for opens, closes in season_on(day).week[day.weekday()]:
            begin = max(start, datetime.combine(day, time(opens), tzinfo=tz))
            end = datetime.combine(day, time(closes), tzinfo=tz)
            if begin < end:
                if begin + left <= end:
                    return begin + left
                left -= end - begin
        day += timedelta(days=1)


def escalation_team(message: Message, doctors: list[Doctor]) -> list[Doctor]:
    """
    The colleagues an escalation reaches: the same department as the doctor who
    has the message. Empty if none of them is here today.
    """
    owner = next((d for d in doctors if d.doctor_id == message.assigned_doctor_id), None)
    return [d for d in doctors if owner and d.department_id == owner.department_id
            and d.doctor_id != owner.doctor_id and d.active and not on_leave(d, _today())]


def _audience(message: Message, overdue: bool, rules: ReviewRules, doctors: list[Doctor]) -> Audience:
    """Emergencies, unassigned and overdue messages must not wait for particular doctors to come online."""
    if (message.assigned_doctor_id is None or message.risk in (RiskLevel.HIGH, None)
            or (overdue and rules.share_overdue)):
        return Audience.EVERYONE
    if message.escalated:
        # An escalation that nobody new sees would be a dead end.
        return Audience.DEPARTMENT if escalation_team(message, doctors) else Audience.EVERYONE
    return Audience.NOBODY


def queue_item(
    message: Message, rules: ReviewRules, doctors: list[Doctor], now: Optional[datetime] = None
) -> QueueItem:
    """`doctors` must include inactive ones."""
    priority = priority_of(message)
    if priority == Priority.URGENT:
        raised = [e.at for e in message.review_history if e.action == ReviewAction.ESCALATE]
        due = (raised[-1] if raised else message.created_at) + timedelta(minutes=rules.urgent_minutes)
    else:
        due = add_clinic_time(message.created_at, rules.soon_minutes if priority == Priority.SOON
                              else rules.routine_minutes)
    overdue = due < (now or utcnow())
    return QueueItem(**message.model_dump(), priority=priority, due_at=due, overdue=overdue,
                     shared_with=_audience(message, overdue, rules, doctors))


def visible_to(item: QueueItem, doctor_id: str, doctors: list[Doctor]) -> bool:
    if item.assigned_doctor_id == doctor_id or item.shared_with == Audience.EVERYONE:
        return True
    department = {d.doctor_id: d.department_id for d in doctors}
    return (item.shared_with == Audience.DEPARTMENT
            and department[doctor_id] == department[item.assigned_doctor_id])


def doctor_queue(doctor_id: str) -> list[QueueItem]:
    """
    Urgent first, then whatever must be answered soonest. Ordering by deadline
    rather than by priority alone means a routine message can't wait forever.
    """
    active_doctor(doctor_id)
    rules, doctors, now = get_review_rules(), list_doctors(include_inactive=True), utcnow()
    waiting = _col("messages").find({"status": MessageStatus.HITL_PENDING.value}, NO_ID)
    items = [queue_item(Message(**d), rules, doctors, now) for d in waiting]
    return sorted((i for i in items if visible_to(i, doctor_id, doctors)),
                  key=lambda i: (i.priority != Priority.URGENT, i.due_at))


# --- What a doctor can do with a waiting message -----------------------------

def doctor_queue_counts() -> tuple[int, int]:
    """(waiting for a doctor, overdue) in the whole clinic."""
    rules, doctors = get_review_rules(), list_doctors(include_inactive=True)
    items = [queue_item(Message(**d), rules, doctors)
             for d in _col("messages").find({"status": MessageStatus.HITL_PENDING.value}, NO_ID)]
    return len(items), sum(i.overdue for i in items)


def _for_review(message_id: str, doctor_id: str) -> tuple[Message, Doctor]:
    doctor, message = active_doctor(doctor_id), get_message(message_id)
    if message is None:
        raise NotFoundError(f"Unknown message_id {message_id}")
    if message.status != MessageStatus.HITL_PENDING:
        raise ClinicRuleError(RESOLVED)
    doctors = list_doctors(include_inactive=True)
    if not visible_to(queue_item(message, get_review_rules(), doctors), doctor_id, doctors):
        raise ForbiddenError(f"This message is assigned to {message.assigned_doctor_name}.")
    return message, doctor


def may_see_message(doctor_id: str, message_id: str) -> Optional[Message]:
    """Its files and health record too: while it is in their queue, or if they worked on it."""
    message = get_message(message_id)
    if message is None:
        return None
    if doctor_id in {message.assigned_doctor_id, message.resolved_by, *(e.by for e in message.review_history)}:
        return message
    doctors = list_doctors(include_inactive=True)
    shared = (message.status == MessageStatus.HITL_PENDING
              and visible_to(queue_item(message, get_review_rules(), doctors), doctor_id, doctors))
    return message if shared else None


def _record(
    message_id: str, doctor: Doctor, action: ReviewAction, updates: dict,
    new_status: Optional[MessageStatus] = None, **details,
) -> Message:
    event = ReviewEvent(action=action, by=doctor.doctor_id, by_name=doctor.name, **details)
    if not update_message(message_id, updates, new_status=new_status,
                          expected_status=MessageStatus.HITL_PENDING, event=event):
        raise ClinicRuleError(RESOLVED)  # someone else was faster
    return get_message(message_id)


def answer_message(message_id: str, payload: DoctorRespondIn) -> Message:
    """Approve the draft, or send the doctor's own words."""
    message, doctor = _for_review(message_id, payload.doctor_id)
    edited = payload.final_response != (message.draft_response or "").strip()
    updates = {
        "final_response": payload.final_response,
        "resolved_by": doctor.doctor_id,
        # Urgent messages can be answered by any doctor; show who really did.
        **assignment_fields(doctor),
        "edited": edited,
    }
    if edited:
        # Edited text may contradict the offer or question, so remove its buttons.
        updates |= {"proposal": None, "appointment_request": None}
    return _record(message_id, doctor, ReviewAction.EDIT if edited else ReviewAction.APPROVE,
                   updates, MessageStatus.HITL_RESOLVED)


def reject_draft(message_id: str, payload: RejectIn) -> Message:
    """
    Throws the draft away with everything that came with it. The message stays
    in the queue: rejecting a bad draft must not leave the patient unanswered.
    """
    message, doctor = _for_review(message_id, payload.doctor_id)
    if not message.draft_response:
        raise ClinicRuleError("There is no draft to reject.")
    return _record(
        message_id, doctor, ReviewAction.REJECT,
        {"draft_response": None, "proposal": None, "appointment_request": None,
         "source_citations": [], "validation": None},
        note=payload.reason, draft=message.draft_response)


def escalate(message_id: str, payload: EscalateIn, notice: str) -> Message:
    """Makes a message urgent: first in the queue of everyone in the same department."""
    message, doctor = _for_review(message_id, payload.doctor_id)
    if priority_of(message) == Priority.URGENT:
        raise ClinicRuleError("This message is already urgent.")
    team = escalation_team(message, list_doctors())
    names = {d.department_id: d.name for d in list_departments()}
    return _record(
        message_id, doctor, ReviewAction.ESCALATE,
        {"escalated": True} | ({"patient_notice": notice} if payload.warn_patient else {}),
        note=payload.reason, to_name=names.get(team[0].department_id) if team else "every doctor")


def assign_message(message_id: str, payload: AssignIn) -> Message:
    """Hand over to a colleague, or take over a message that is shown to everyone."""
    message, doctor = _for_review(message_id, payload.doctor_id)
    to = active_doctor(payload.to_doctor_id)
    if to.doctor_id == message.assigned_doctor_id:
        raise ClinicRuleError(f"This message is already with {to.name}.")
    if on_leave(to, _today()):
        raise ClinicRuleError(f"{to.name} is on leave today. Please choose someone else.")
    return _record(message_id, doctor, ReviewAction.ASSIGN, assignment_fields(to),
                   to_name=to.name, note=payload.note)


# --- Availability ------------------------------------------------------------

def slots_for_day(doctor: Doctor, day: date) -> list[Slot]:
    """One-hour slots in clinic local time. None on leave or if inactive."""
    if not doctor.active or on_leave(doctor, day):
        return []
    hours = [h for start, end in season_on(day).week[day.weekday()] for h in range(start, end)]
    starts = [datetime.combine(day, time(h), tzinfo=get_settings().tz) for h in hours]
    return [(s, s + APPOINTMENT_LENGTH) for s in starts]


def works_at(doctor: Doctor, start: datetime) -> bool:
    day = start.astimezone(get_settings().tz).date()
    return any(s == start for s, _ in slots_for_day(doctor, day))


def free_slots(
    doctors: list[Doctor], earliest: datetime, search_days: int = SEARCH_DAYS
) -> dict[str, list[Slot]]:
    """Open slots per doctor, with one query for all doctors and days together."""
    first_day = earliest.astimezone(get_settings().tz).date()
    days = [first_day + timedelta(days=i) for i in range(search_days)]
    window_end = datetime.combine(days[-1] + timedelta(days=1), time(0), tzinfo=get_settings().tz)
    booked = {
        (a["doctor_id"], a["start"])
        for a in _col("appointments").find(
            {
                "doctor_id": {"$in": [d.doctor_id for d in doctors]},
                "status": AppointmentStatus.BOOKED.value,
                "start": {"$gte": earliest, "$lt": window_end},
            },
            NO_ID,
        )
    }
    return {
        d.doctor_id: [s for day in days for s in slots_for_day(d, day)
                      if s[0] >= earliest and (d.doctor_id, s[0]) not in booked]
        for d in doctors
    }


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


def find_options(
    candidates: list[Doctor],
    wanted_date: Optional[date] = None,
    wanted_time: Optional[time] = None,
    patient_busy: Iterable[datetime] = (),
    now: Optional[datetime] = None,
) -> tuple[list[OfferOption], bool]:
    """
    Up to three slots to choose from, and whether they are what was asked for.
    If not, offers the nearest opening with the wanted doctors, plus colleagues
    in the same department who are free at the time asked for.
    """
    tz, now = get_settings().tz, now or utcnow()
    earliest, date_is_past = now, False
    if wanted_date:
        date_is_past = wanted_date < now.astimezone(tz).date()
        if not date_is_past:
            earliest = max(now, datetime.combine(wanted_date, time(0), tzinfo=tz))

    departments = {d.department_id for d in candidates}
    ids = {d.doctor_id for d in candidates}
    colleagues = [d for d in list_doctors() if d.department_id in departments and d.doctor_id not in ids]
    busy = set(patient_busy)
    slots = {i: [s for s in found if s[0] not in busy]
             for i, found in free_slots(candidates + colleagues, earliest).items()}

    def exact(d: Doctor) -> Optional[Slot]:
        if date_is_past:
            return None
        return next((s for s in slots[d.doctor_id]
                     if (wanted_date is None or s[0].date() == wanted_date)
                     and (wanted_time is None or s[0].time() == wanted_time)), None)

    def nearest(d: Doctor) -> Optional[Slot]:
        found = slots[d.doctor_id]
        if wanted_date and wanted_time and not date_is_past:
            moment = datetime.combine(wanted_date, wanted_time, tzinfo=tz)
            return next((s for s in found if s[0] >= moment), None) or next(iter(found), None)
        return next(iter(found), None)

    def options(doctors: list[Doctor], pick) -> list[OfferOption]:
        found = [(d, s) for d in doctors if (s := pick(d))]
        found.sort(key=lambda x: x[1][0])  # stable: keeps "best doctor first" on ties
        return [OfferOption(doctor_id=d.doctor_id, doctor_name=d.name, start=s[0], end=s[1])
                for d, s in found]

    if as_asked := options(candidates, exact):
        return as_asked[:MAX_OPTIONS], True
    own = options(candidates, nearest)
    others = options(colleagues, exact) or ([] if own else options(colleagues, nearest))
    return (own[: MAX_OPTIONS - 1 if others else MAX_OPTIONS] + others)[:MAX_OPTIONS], False


# --- Appointments: queries ---------------------------------------------------

def insert_appointment(appointment: Appointment) -> None:
    _col("appointments").insert_one(appointment.model_dump())


def get_appointment(appointment_id: str) -> Optional[Appointment]:
    doc = _col("appointments").find_one({"appointment_id": appointment_id}, NO_ID)
    return Appointment(**doc) if doc else None


def _upcoming(query: dict) -> list[Appointment]:
    cursor = _col("appointments").find(
        {**query, "status": AppointmentStatus.BOOKED.value, "start": {"$gte": utcnow()}}, NO_ID)
    return [Appointment(**d) for d in cursor.sort("start", 1)]


def get_upcoming_appointments(patient_id: str) -> list[Appointment]:
    return _upcoming({"patient_id": patient_id})


def get_doctor_appointments(doctor_id: str) -> list[DoctorAppointmentView]:
    """
    Adding leave never cancels a booking silently. Bookings that no longer fit
    are flagged, so a person can contact the patient.
    """
    doctor = get_doctor(doctor_id)
    return [
        DoctorAppointmentView(appointment_id=a.appointment_id, patient_id=a.patient_id,
                              start=a.start, conflict=not works_at(doctor, a.start))
        for a in _upcoming({"doctor_id": doctor_id})
    ]


# --- Appointments: offers ----------------------------------------------------

class AppointmentWish(BaseModel):
    """What the patient asked for, after every LLM value has been checked."""
    action: AppointmentAction
    doctor_ids: list[str] = Field(default_factory=list)  # who they want to see
    mentioned_ids: list[str] = Field(default_factory=list)  # every doctor named
    unknown_doctor: bool = False
    department_id: Optional[str] = None
    wanted_date: Optional[date] = None
    wanted_time: Optional[time] = None


class AppointmentReply(NamedTuple):
    text: str
    proposal: Optional[AppointmentProposal] = None
    # Suggested answers, if the clinic has to ask which department or doctor.
    choices: list[str] = []


def _ask_who(patient_id: str, lines: list[str]) -> AppointmentReply:
    """
    Nothing is offered until the patient has said who they want to see. A saved
    preference is only suggested first, never assumed.
    """
    doctors = list_doctors()
    staffed = [(d, names) for d in list_departments()
               if (names := [x.name for x in doctors if x.department_id == d.department_id])]
    patient = get_patient(patient_id)
    preferred = [d.name for d in doctors if patient and d.doctor_id == patient.preferred_doctor_id]
    names = [d.name for d, _ in staffed]
    if patient and not preferred:
        preferred = [d.name for d, _ in staffed if d.department_id == patient.preferred_department_id]
    lines.append("Which department or doctor would you like to see?")
    listing = "\n".join(f"- {d.name}: {', '.join(who)}" for d, who in staffed)
    ending = "Please choose below, or reply with a department or a doctor's name."
    if default := next((d.name for d, _ in staffed if d.is_default), None):
        ending += f" If you are not sure, choose {default}."
    return AppointmentReply(f"{' '.join(lines)}\n{listing}\n\n{ending}",
                            choices=list(dict.fromkeys(preferred + names)))


def _describe(options: list[OfferOption], specialties: dict[str, str]) -> str:
    return "\n".join(
        f"- {format_slot(o.start)} with {o.doctor_name}{specialties.get(o.doctor_id, '')}"
        for o in options)


def propose_appointment_change(patient_id: str, wish: AppointmentWish) -> AppointmentReply:
    """
    Reply text plus an offer, or a question if the patient hasn't said who they
    want to see. The wording is fixed rather than LLM-written, so the reply can
    never claim something that didn't happen.
    """
    department_names = {d.department_id: d.name for d in list_departments()}
    doctors = {d.doctor_id: d for d in list_doctors(include_inactive=True)}
    specialties = {i: f" ({department_names[d.department_id]})" for i, d in doctors.items()
                   if d.department_id in department_names}
    upcoming = get_upcoming_appointments(patient_id)
    booked = [
        OfferOption(
            doctor_id=a.doctor_id, start=a.start, end=a.end, appointment_id=a.appointment_id,
            doctor_name=doctors[a.doctor_id].name if a.doctor_id in doctors else "the doctor")
        for a in upcoming
    ]
    # "Cancel my appointment with Dr. Rao" narrows down which one is meant.
    meant = [o for o in booked if o.doctor_id in wish.mentioned_ids] or booked

    if wish.action == AppointmentAction.VIEW:
        if not booked:
            return AppointmentReply("You have no upcoming appointments. To book one, tell us which "
                                    "department or doctor you would like to see.")
        return AppointmentReply(f"Your upcoming appointments:\n{_describe(meant, specialties)}")

    if wish.action == AppointmentAction.CANCEL:
        if not booked:
            return AppointmentReply("I couldn't find an upcoming appointment to cancel.")
        tz = get_settings().tz
        meant = [o for o in meant if o.start.astimezone(tz).date() == wish.wanted_date] or meant
        question = ("It is still booked. Please confirm below if you want to cancel it."
                    if len(meant) == 1 else
                    "All of these are still booked. Please choose below which one to cancel.")
        return AppointmentReply(f"{_describe(meant, specialties)}\n\n{question}",
                                AppointmentProposal(action=wish.action, options=meant))

    # Nothing to move, so treat a reschedule as a new booking.
    action = wish.action if booked else AppointmentAction.BOOK
    current = None
    if action == AppointmentAction.RESCHEDULE:
        if len(meant) > 1:
            return AppointmentReply(
                f"You have more than one appointment:\n{_describe(meant, specialties)}\n\n"
                "Please send a new message naming the doctor and the new time, for example: "
                f"\"Move my appointment with {meant[0].doctor_name} to Monday at 10 AM\".")
        current = meant[0]

    lines = []
    if wish.unknown_doctor and not wish.doctor_ids:
        lines.append("I couldn't find that doctor at this clinic.")
    department_id = wish.department_id
    if department_id and not any(d.active and d.department_id == department_id for d in doctors.values()):
        lines.append(f"There is no doctor in {department_names.get(department_id, 'that department')} right now.")
        department_id = None
    if not current and not wish.doctor_ids and not department_id and any(d.active for d in doctors.values()):
        return _ask_who(patient_id, lines)

    doctor = doctors.get(current.doctor_id) if current else None
    if doctor and not wish.doctor_ids and department_id in (None, doctor.department_id):
        # Moving an appointment keeps its doctor unless another one was asked for.
        candidates = [doctor] if doctor.active else candidate_doctors(patient_id, [], doctor.department_id)
    else:
        candidates = candidate_doctors(patient_id, wish.doctor_ids, department_id)
    if not candidates:
        return AppointmentReply("Sorry, no doctors are available for booking right now.")

    options, as_asked = find_options(
        candidates, wish.wanted_date, wish.wanted_time,
        patient_busy=[o.start for o in booked if o != current],
    )
    who = candidates[0].name if len(candidates) == 1 else "our doctors"
    if not options:
        lines.append(f"Sorry, there are no open appointments with {who} in the {SEARCH_DAYS} days "
                     "from the date you asked about. Please try another date or doctor.")
        return AppointmentReply(" ".join(lines))
    if not as_asked:
        lines.append(f"The time you asked for isn't available with {who}.")
    if current:
        lines.append(f"Your current appointment is {format_slot(current.start)} "
                     f"with {current.doctor_name}.")
    lines.append("This time is open:" if len(options) == 1 else "These times are open:")
    done, verb = ("moved", "move it") if current else ("booked", "book it")
    ending = (f"Nothing is {done} yet. Please confirm below to {verb}." if len(options) == 1
              else f"Nothing is {done} yet. Please choose one below.")
    if action == AppointmentAction.BOOK and booked:
        ending += f"\n\nYou already have:\n{_describe(booked, specialties)}"
    return AppointmentReply(f"{' '.join(lines)}\n{_describe(options, specialties)}\n\n{ending}",
                            AppointmentProposal(action=action, options=options, current=current))


# --- Appointments: confirmed changes -----------------------------------------

def _apply(
    patient_id: str, message_id: str, p: AppointmentProposal, option: OfferOption
) -> tuple[bool, str]:
    """Make the change. The database, not an earlier read, has the final say."""
    stale = "That appointment has changed since this offer. Please send a new request."
    old = option if p.action == AppointmentAction.CANCEL else p.current
    if old is not None and old.start <= utcnow():
        return False, stale
    if p.action != AppointmentAction.CANCEL:
        if option.start <= utcnow():
            return False, "That time has already passed. Please send a new request."
        # The doctor may have taken leave since the offer.
        if not works_at(get_doctor(option.doctor_id), option.start):
            return False, (f"Sorry, {option.doctor_name} is no longer available then. "
                           "Please send a new request.")

    event = AppointmentEvent(action=p.action, doctor_id=option.doctor_id, start=option.start,
                             message_id=message_id)
    when = f"{format_slot(option.start)} with {option.doctor_name}"
    try:
        if p.action == AppointmentAction.BOOK:
            insert_appointment(Appointment(
                appointment_id=new_appointment_id(), patient_id=patient_id,
                doctor_id=option.doctor_id, start=option.start, end=option.end, history=[event],
            ))
            return True, f"Booked: {when}."

        if p.action == AppointmentAction.RESCHEDULE:
            changes = {"start": option.start, "end": option.end, "doctor_id": option.doctor_id}
            done = f"Moved: your appointment is now {when}."
        else:
            changes = {"status": AppointmentStatus.CANCELLED.value}
            done = f"Cancelled: {when}."
        # Only if it is still exactly the appointment the patient was shown.
        matched = _col("appointments").update_one(
            {
                "appointment_id": old.appointment_id, "patient_id": patient_id,
                "doctor_id": old.doctor_id, "start": old.start,
                "status": AppointmentStatus.BOOKED.value,
            },
            {"$set": changes, "$push": {"history": event.model_dump()}},
        ).matched_count
        return (True, done) if matched else (False, stale)
    except DuplicateKeyError:
        return False, "Sorry, that time was just taken. Please send a new request."


def _finish_answer(message_id: str, ok: bool, outcome: str) -> None:
    status = ProposalStatus.CONFIRMED if ok else ProposalStatus.FAILED
    _col("messages").update_one(
        {"message_id": message_id, "proposal.status": ProposalStatus.PROCESSING.value},
        {"$set": {"proposal.status": status.value, "updated_at": utcnow()},
         "$push": {"follow_ups": FollowUp(sender=Sender.CLINIC, text=outcome).model_dump()}})


def answer_proposal(
    message_id: str, patient_id: str, accept: bool, option: int = 0
) -> Optional[Message]:
    """
    Record the patient's answer, then act on it. Both the answer and the result
    are stored as chat entries. Returns None if there is no such open offer
    (already answered, not this patient's, or not approved by the doctor yet).
    """
    message = get_message(message_id)
    if message is None or message.proposal is None:
        return None
    proposal = message.proposal
    if accept and option >= len(proposal.options):
        return None

    now = utcnow()
    if accept:
        chosen = proposal.options[option]
        entries = [FollowUp(sender=Sender.PATIENT, text=proposal.label(chosen), at=now)]
    else:
        entries = [FollowUp(sender=Sender.PATIENT, text="No, thanks", at=now),
                   FollowUp(sender=Sender.CLINIC, text="No changes were made.", at=now)]
    # Claimed and saved in one step: a double click can't act twice, and the
    # answer is on record even if the server stops right after it.
    claimed = _col("messages").find_one_and_update(
        {
            "message_id": message_id,
            "patient_id": patient_id,
            "status": {"$in": [MessageStatus.AUTO_SENT.value, MessageStatus.HITL_RESOLVED.value]},
            "proposal.status": ProposalStatus.PENDING.value,
        },
        {
            "$set": {
                "proposal.status": (ProposalStatus.PROCESSING if accept
                                    else ProposalStatus.DECLINED).value,
                "proposal.chosen": option if accept else None,
                "proposal.answered_at": now,
                "updated_at": now,
            },
            "$push": {"follow_ups": {"$each": [e.model_dump() for e in entries]}},
        },
        return_document=ReturnDocument.AFTER,
    )
    if claimed is None:
        return None
    if accept:
        try:
            ok, outcome = _apply(patient_id, message_id, proposal, chosen)
        except Exception:
            _finish_answer(message_id, False, "Something went wrong. Please send a new request.")
            raise
        _finish_answer(message_id, ok, outcome)
    return get_message(message_id)


# --- Failures and crashes ----------------------------------------------------

def fail_to_hitl(message_id: str, reason: str) -> bool:
    """Hand an unfinished message to a doctor. Never touches a finished one."""
    message = get_message(message_id)
    if message is None:
        return False
    return update_message(
        message_id,
        {"hitl_reason": reason,
         **assignment_fields(assign_doctor(message.patient_id, [], message.department_id))},
        new_status=MessageStatus.HITL_PENDING,
        expected_status=MessageStatus.PENDING,
    )


def finish_interrupted_offers(older_than: timedelta = timedelta(minutes=1)) -> int:
    """
    A confirmation takes well under a second. One that is still being made after
    a minute was cut off by a crash, so it gets its true result here.
    """
    stuck = {"proposal.status": ProposalStatus.PROCESSING.value, "updated_at": {"$lt": utcnow() - older_than}}
    docs = list(_col("messages").find(stuck, NO_ID))
    for doc in docs:
        # The appointment's own history says whether the change was made.
        made = _col("appointments").find_one({"history.message_id": doc["message_id"]}, NO_ID)
        _finish_answer(doc["message_id"], bool(made), "Your change was completed." if made else
                       "Your change could not be completed. Please send a new request.")
    return len(docs)


# --- Upgrade from Milestone 1 ------------------------------------------------

MILESTONE_1_DOCTOR = "D001"  # the only doctor Milestone 1 had


def migrate_from_milestone_1() -> int:
    """
    Milestone 1 stored one slot per offer and the result as a single line.
    Turn those into options and chat entries. Safe to run on every start.
    """
    old = list(_col("messages").find({"proposal.outcome": {"$exists": True}}, NO_ID))
    if not old:
        return 0
    names = {d.doctor_id: d.name for d in list_doctors(include_inactive=True)}
    name = names.get(MILESTONE_1_DOCTOR, "Dr. Sharma")  # not seeded yet: the old default name

    def option(start: datetime, end: Optional[datetime], appointment_id: Optional[str]) -> OfferOption:
        return OfferOption(doctor_id=MILESTONE_1_DOCTOR, doctor_name=name, start=start,
                           end=end or start + APPOINTMENT_LENGTH, appointment_id=appointment_id)

    for doc in old:
        p = doc["proposal"]
        current = (option(p["current_start"], None, p["appointment_id"])
                   if p.get("current_start") else None)
        cancel = p["action"] == AppointmentAction.CANCEL.value
        target = current if cancel else option(p["start"], p.get("end"), None)
        answered = p["status"] != ProposalStatus.PENDING.value
        declined = p["status"] == ProposalStatus.DECLINED.value
        proposal = AppointmentProposal(
            action=p["action"], options=[target], current=None if cancel else current,
            # Milestone 1 briefly marked an offer CONFIRMED before writing the result.
            status=p["status"] if p.get("outcome") or not answered else ProposalStatus.FAILED,
            chosen=0 if answered and not declined else None,
            answered_at=doc["updated_at"] if answered else None,
        )
        entries = []
        if answered:
            said = "No, thanks" if declined else proposal.label(target)
            result = p.get("outcome") or "This change may not have completed. Please check with the clinic."
            entries = [FollowUp(sender=Sender.PATIENT, text=said, at=doc["updated_at"]),
                       FollowUp(sender=Sender.CLINIC, text=result, at=doc["updated_at"])]
        _col("messages").update_one({"message_id": doc["message_id"]}, {"$set": {
            "proposal": proposal.model_dump(), "follow_ups": [e.model_dump() for e in entries]}})
    return len(old)
