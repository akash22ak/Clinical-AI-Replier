"""
What the bell shows. Worked out from messages, bookings and the activity log
when somebody looks, so it can't disagree with them. Stored is only when each
person last looked, and up to when they cleared the list. A doctor's news about a message disappears once it is answered.
"""
from datetime import datetime, timedelta

from app.clinic import doctor_queue, get_upcoming_appointments, list_doctors, queue_items
from app.data import (
    Account,
    Appointment,
    AppointmentAction,
    Message,
    MessageStatus,
    Notification,
    Priority,
    ProposalStatus,
    QueueItem,
    ReviewAction,
    Role,
    Sender,
    format_slot,
    utcnow,
)
from app.functions import NO_ID, _col, _shared

KEPT, SHOWN = timedelta(days=14), 30
REMIND = timedelta(days=1)
SLOW = timedelta(minutes=15)  # a wait for the AI the admin should know about


def _about(message: Message) -> str:
    text = " ".join(message.text.split())
    return f"“{text[:60]}{'...' if len(text) > 60 else ''}”" if text else "your files"


def _for_patient(patient_id: str, since: datetime) -> list[Notification]:
    found = []
    for doc in _col("messages").find({"patient_id": patient_id, "updated_at": {"$gt": since}}, NO_ID):
        m = Message(**doc)
        if m.status in (MessageStatus.AUTO_SENT, MessageStatus.HITL_RESOLVED):
            who = m.assigned_doctor_name if m.status == MessageStatus.HITL_RESOLVED else None
            found.append(Notification(at=m.status_history[-1].at, text=f"{who or 'The clinic'} answered {_about(m)}"))
        elif m.patient_notice:
            raised = [e.at for e in m.review_history if e.action == ReviewAction.ESCALATE]
            found.append(Notification(at=raised[-1] if raised else m.created_at,
                                      text="Please read the emergency notice in your chat."))
        found += [Notification(at=f.at, text=f.text) for f in m.follow_ups if f.sender == Sender.CLINIC]
    names = {d.doctor_id: d.name for d in list_doctors(include_inactive=True)}
    for a in get_upcoming_appointments(patient_id):
        at, booked = a.start - REMIND, a.history[-1].at if a.history else a.start - KEPT
        if booked < at <= utcnow():  # not if it was booked just now: they know
            found.append(Notification(
                at=at, text=f"Reminder: {format_slot(a.start)} with {names.get(a.doctor_id, 'your doctor')}"))
    return found


def _waiting(item: QueueItem, doctor_id: str) -> Notification:
    """The latest reason why this message needs this doctor."""
    if item.overdue:
        return Notification(at=item.due_at, text=f"Overdue: the message from {item.patient_id}")
    for e in reversed(item.review_history):
        if e.by != doctor_id and e.action == ReviewAction.ESCALATE:
            return Notification(at=e.at, text=f"{e.by_name} escalated a message from {item.patient_id}")
        if e.by != doctor_id and e.action == ReviewAction.ASSIGN and item.assigned_doctor_id == doctor_id:
            return Notification(at=e.at, text=f"{e.by_name} handed you a message from {item.patient_id}")
    urgent = "Urgent: new" if item.priority == Priority.URGENT else "New"
    arrived = next((s.at for s in item.status_history if s.status == MessageStatus.HITL_PENDING), item.created_at)
    return Notification(at=arrived, text=f"{urgent} message from {item.patient_id}")


def _for_doctor(doctor_id: str, since: datetime) -> list[Notification]:
    found = [_waiting(item, doctor_id) for item in doctor_queue(doctor_id)]
    for doc in _col("appointments").find({"history.doctor_id": doctor_id, "history.at": {"$gt": since}}, NO_ID):
        a, before = Appointment(**doc), None
        for e in a.history:
            slot = format_slot(e.start)
            if e.doctor_id == doctor_id:
                did = {AppointmentAction.BOOK: "booked", AppointmentAction.CANCEL: "cancelled"}.get(
                    e.action, "moved an appointment to")
                found.append(Notification(at=e.at, text=f"{a.patient_id} {did} {slot}"))
            elif before == doctor_id:
                found.append(Notification(at=e.at, text=f"{a.patient_id} moved an appointment to another doctor"))
            before = e.doctor_id
    declined = {"resolved_by": doctor_id, "proposal.status": ProposalStatus.DECLINED.value,
                "proposal.answered_at": {"$gt": since}}
    found += [Notification(at=d["proposal"]["answered_at"], text=f"{d['patient_id']} declined the appointment you sent")
              for d in _col("messages").find(declined, NO_ID)]
    return found


ADMIN_NEWS = {"registered": "New patient registered: {name} ({target})",
              "was locked out": "Login {username} was locked after too many wrong passwords"}


def _for_admin(since: datetime) -> list[Notification]:
    found = [Notification(at=d["at"], text=ADMIN_NEWS[d["action"]].format(**d))
             for d in _col("activity").find({"action": {"$in": list(ADMIN_NEWS)}, "at": {"$gt": since}}, NO_ID)]
    found += [Notification(at=i.due_at, text=f"Overdue: a message for {i.assigned_doctor_name or 'any doctor'}")
              for i in queue_items() if i.overdue]
    slow = list(_col("messages").find(
        {"status": MessageStatus.PENDING.value, "created_at": {"$lt": utcnow() - SLOW}}, {"created_at": 1}))
    if slow:
        found.append(Notification(
            at=min(d["created_at"] for d in slow) + SLOW,
            text=f"The AI is slow or not running: {len(slow)} waiting for over 15 minutes. See System."))
    return found


def list_notifications(user: Account) -> list[Notification]:
    """Newest first."""
    now = utcnow()
    since = max(now - KEPT, user.notifications_cleared_at or now - KEPT)
    if user.role == Role.PATIENT:
        found = _for_patient(user.person_id, since)
    elif user.role == Role.DOCTOR:
        found = _for_doctor(user.person_id, since)
    else:
        found = _for_admin(since)
    # Never looked: only the last day is new, not everything from before the bell existed.
    seen = user.notifications_seen_at or now - timedelta(days=1)
    for n in found:
        n.unread = n.at > seen
    return sorted((n for n in found if n.at > since), key=lambda n: n.at, reverse=True)[:SHOWN]


def mark_seen(user: Account, until: datetime) -> None:
    """`until` is the newest one on the screen: anything that arrived since then stays new."""
    _shared("users").update_one(
        {"username": user.username}, {"$max": {"notifications_seen_at": min(until, utcnow())}})


def clear(user: Account, until: datetime) -> None:
    """Empties the list only. A doctor's messages stay in the queue, and come back here if they get overdue."""
    until = min(until, utcnow())
    _shared("users").update_one(
        {"username": user.username}, {"$max": {"notifications_seen_at": until, "notifications_cleared_at": until}})
