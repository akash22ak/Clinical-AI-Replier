"""
Doctor and clinic staff dashboard:
    streamlit run streamlit_doctor.py --server.port 8502

Tabs: messages (left: the queue, one at a time, most urgent first; right: what
this doctor already answered), the doctor's schedule and leave, and clinic setup.
"""
import re
from datetime import date, datetime

import requests
import streamlit as st

from app.config import get_settings

settings = get_settings()
API = settings.backend_base_url
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Doctor Dashboard", page_icon="👩‍⚕️", layout="wide")
st.title("👩‍⚕️ Doctor Dashboard")
# st.text shows messages exactly as typed (no Markdown), but doesn't wrap by itself.
st.markdown("<style>[data-testid='stText'] * {white-space: pre-wrap; overflow-wrap: anywhere; "
            "font-family: inherit}</style>", unsafe_allow_html=True)

# Set before a rerun, shown after it: anything drawn just before is wiped.
if flash := st.session_state.pop("flash", None):
    getattr(st, flash[0])(flash[1])


def call(method: str, path: str, **kwargs):
    r = requests.request(method, f"{API}{path}", timeout=10, **kwargs)
    r.raise_for_status()
    return r.json()


def explain(e: requests.RequestException) -> str:
    if e.response is None:
        return f"Could not reach the backend: {e}"
    try:
        detail = e.response.json()["detail"]
    except (ValueError, KeyError):
        return f"Server error ({e.response.status_code}). Please try again."
    if isinstance(detail, list):  # validation errors come as a list
        detail = "; ".join(d["msg"].removeprefix("Value error, ") for d in detail)
    return str(detail)


def save(done: str, method: str, path: str, **kwargs) -> None:
    """Make a change, then reload with a confirmation; on failure say why."""
    try:
        call(method, path, **kwargs)
    except requests.RequestException as e:
        st.error(explain(e))
        return
    st.session_state["flash"] = ("success", done)
    st.rerun()


# --- Review queue ------------------------------------------------------------

def move(step: int) -> None:
    st.session_state["idx"] = st.session_state.get("idx", 0) + step


def submit(message_id: str, text: str) -> None:
    try:
        call("POST", f"/doctor/respond/{message_id}",
             json={"doctor_id": doctor_id, "final_response": text})
        st.session_state["flash"] = ("success", "Sent.")
    except requests.RequestException as e:
        if e.response is None or e.response.status_code != 409:
            st.error(f"Nothing was sent. {explain(e)}")
            return
        st.session_state["flash"] = ("warning", "That message was already resolved.")
    st.rerun()


def queue_section() -> None:
    try:
        queue = call("GET", "/doctor/queue", params={"doctor_id": doctor_id})
    except requests.RequestException as e:
        st.error(f"Could not load the queue. {explain(e)}")
        return
    if not queue:
        st.info("No messages waiting for review.")
        return
    st.caption(f"{len(queue)} waiting")

    idx = st.session_state["idx"] = min(max(st.session_state.get("idx", 0), 0), len(queue) - 1)
    m = queue[idx]
    mid = m["message_id"]

    back, label, skip = st.columns([1, 2, 1])
    back.button("← Back", on_click=move, args=(-1,), disabled=idx == 0)
    label.markdown(f"**Message {idx + 1} of {len(queue)}**")
    skip.button("Skip →", on_click=move, args=(1,), disabled=idx == len(queue) - 1)

    with st.container(border=True):
        # A message that failed before classification has no risk or confidence.
        confidence = m.get("risk_confidence")
        risk = m.get("risk") or "not assessed"
        risk += f" ({confidence:.2f})" if confidence is not None else ""
        st.markdown(f"**Patient:** {m['patient_id']} | **Intent:** {m.get('intent') or 'not assessed'}"
                    f" | **Risk:** {risk}")
        if m.get("assigned_doctor_id") != doctor_id:
            st.info(f"Assigned to {m.get('assigned_doctor_name') or 'no one'}. "
                    "Urgent and unassigned messages are shown to every doctor.")
        st.warning(f"**Why this needs a doctor:** {m.get('hitl_reason') or 'not recorded'}")
        st.markdown("**Patient message**")
        st.text(m["text"])

        claims = (m.get("validation") or {}).get("unsupported_claims") or []
        if claims:
            st.markdown("**Check these points in the draft**")
            for claim in claims:
                st.text(f"• {claim}")
        if m.get("patient_notice"):
            st.caption("The patient has already been shown the emergency notice.")

        with st.expander("AI's internal reasoning (never shown to the patient)"):
            st.text(m.get("clinical_reasoning") or "(none)")
            if m.get("source_citations"):
                st.caption("Sources: " + ", ".join(m["source_citations"]))

        text = st.text_area("Response to send", value=m.get("draft_response") or "",
                            key=f"resp_{mid}", height=150, max_chars=2000)
        if m.get("proposal"):
            st.caption("Sent unchanged, the patient can confirm this appointment offer. "
                       "Editing the text removes the offer.")
        if st.button("✅ Approve & send", key=f"send_{mid}", type="primary", disabled=not text.strip()):
            submit(mid, text)


# --- Answered messages -------------------------------------------------------

def local(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(settings.tz)


def answered_section() -> None:
    try:
        answered = call("GET", "/doctor/answered", params={"doctor_id": doctor_id})
    except requests.RequestException as e:
        st.error(f"Could not load answered messages. {explain(e)}")
        return
    if not answered:
        st.info("Messages you answer will appear here.")
        return
    st.caption(f"{len(answered)} answered, latest first" + (" (latest 50)" if len(answered) == 50 else ""))
    for m in answered:
        when = local(m["status_history"][-1]["at"])
        with st.expander(f"✅ {when:%d %b, %H:%M} · {m['patient_id']}"):
            st.caption(f"Patient message, {local(m['created_at']):%d %b, %H:%M}")
            st.text(m["text"])
            st.caption("Your answer" + (" (you edited the AI draft)" if m["edited"] and m.get("draft_response") else ""))
            st.text(m["final_response"])
            for f in m["follow_ups"]:  # the patient's reply to an appointment offer
                st.caption(f"{'Patient' if f['sender'] == 'PATIENT' else 'Clinic'}, {local(f['at']):%d %b, %H:%M}")
                st.text(f["text"])


def messages_tab() -> None:
    st.button("🔄 Refresh")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("📥 In queue")
        queue_section()
    with right:
        st.subheader("✅ Answered")
        answered_section()


# --- Schedule and leave ------------------------------------------------------

def hours_to_text(schedule: dict, day: int) -> str:
    return ", ".join(f"{h['start']}-{h['end']}" for h in schedule["hours"] if h["weekday"] == day)


def text_to_hours(day: int, text: str) -> list[dict]:
    periods = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        m = re.fullmatch(r"(\d{1,2})(?::00)?\s*-\s*(\d{1,2})(?::00)?", part)
        if not m:
            raise ValueError(f"{DAYS[day]}: \"{part}\" is not a time range. Use whole hours, like 9-12.")
        periods.append({"weekday": day, "start": int(m[1]), "end": int(m[2])})
    return periods


def schedule_tab() -> None:
    try:
        appointments = call("GET", f"/doctors/{doctor_id}/appointments")
    except requests.RequestException as e:
        st.error(explain(e))
        return
    conflicts = [a for a in appointments if a["conflict"]]
    if conflicts:
        st.error(f"{len(conflicts)} booked appointment(s) no longer fit these hours or leave. "
                 "They are still booked: please contact the patients.")
    st.subheader("Upcoming appointments")
    for a in appointments:
        start = local(a["start"])
        st.text(f"{'⚠️ ' if a['conflict'] else ''}{start:%a %d %b %Y, %H:%M}  {a['patient_id']}")
    if not appointments:
        st.caption("None.")

    st.subheader("Weekly hours")
    st.caption("24-hour clock, whole hours, e.g. 9-12, 13-17. Leave a day empty if not working.")
    with st.form(f"hours_{doctor_id}"):
        texts = [st.text_input(name, value=hours_to_text(doctor["schedule"], i), key=f"h_{doctor_id}_{i}")
                 for i, name in enumerate(DAYS)]
        if st.form_submit_button("Save weekly hours"):
            try:
                hours = [h for i, t in enumerate(texts) for h in text_to_hours(i, t)]
            except ValueError as e:
                st.error(str(e))
            else:
                save("Weekly hours saved.", "PUT", f"/doctors/{doctor_id}/schedule", json={"hours": hours})

    st.subheader("Leave")
    for t in doctor["time_off"]:
        left, right = st.columns([3, 1])
        left.text(f"{t['start_date']} to {t['end_date']}  {t['reason']}")
        if right.button("Remove", key=f"leave_{t['time_off_id']}"):
            save("Leave removed.", "DELETE", f"/doctors/{doctor_id}/time-off/{t['time_off_id']}")
    with st.form(f"leave_{doctor_id}", clear_on_submit=True):
        first = st.date_input("First day", value=date.today())
        last = st.date_input("Last day", value=date.today())
        reason = st.text_input("Reason (never shown to patients)")
        if st.form_submit_button("Add leave"):
            save("Leave added.", "POST", f"/doctors/{doctor_id}/time-off",
                 json={"start_date": str(first), "end_date": str(last), "reason": reason})


# --- Clinic setup ------------------------------------------------------------

def setup_tab() -> None:
    names = {d["department_id"]: d["name"] for d in departments}
    st.subheader("Doctors")
    for d in all_doctors:
        left, right = st.columns([3, 1])
        left.text(f"{d['doctor_id']}  {d['name']}, {names.get(d['department_id'], '?')}"
                  f"{'' if d['active'] else '  (inactive)'}")
        if right.button("Deactivate" if d["active"] else "Activate", key=f"active_{d['doctor_id']}"):
            save("Saved.", "PUT", f"/doctors/{d['doctor_id']}/active/{str(not d['active']).lower()}")

    by_id = {d["doctor_id"]: d for d in all_doctors}
    target = st.selectbox("Add or edit a doctor", ["", *by_id],
                          format_func=lambda i: by_id[i]["name"] if i else "New doctor")
    old = by_id.get(target, {"name": "", "department_id": next(iter(names), None), "profile": ""})
    with st.form(f"doctor_form_{target}", clear_on_submit=not target):
        name = st.text_input("Name", value=old["name"], placeholder="e.g. Asha Menon")
        department = st.selectbox("Department", list(names), format_func=names.get,
                                  index=list(names).index(old["department_id"]) if names else 0)
        profile = st.text_input("Short profile", value=old["profile"])
        if not target:
            st.caption("A new doctor can be booked once their weekly hours are set.")
        if st.form_submit_button("Save doctor"):
            save("Doctor saved.", "PUT" if target else "POST", f"/doctors/{target}" if target else "/doctors",
                 json={"name": name, "department_id": department, "profile": profile})

    st.subheader("Departments")
    for d in departments:
        st.text(f"{d['name']}: {d['description']}")
    with st.form("department_form"):
        name = st.text_input("New department")
        description = st.text_input("What it treats")
        keywords = st.text_input("Words patients use, separated by commas", placeholder="eye, vision, glasses")
        if st.form_submit_button("Add department"):
            save("Department added.", "POST", "/departments", json={
                "name": name, "description": description,
                "keywords": [k.strip() for k in keywords.split(",") if k.strip()]})


# --- Page --------------------------------------------------------------------

try:
    all_doctors, departments = call("GET", "/doctors/all"), call("GET", "/departments")
except requests.RequestException as e:
    st.error(explain(e))
    st.stop()
active = {d["doctor_id"]: d for d in all_doctors if d["active"]}
if not active:
    st.error("No doctors found. Run: python -m app.seed")
    st.stop()

if st.session_state.get("doctor_id") not in active:
    st.session_state.pop("doctor_id", None)  # the selected doctor was just deactivated
doctor_id = st.selectbox("Doctor", list(active), format_func=lambda i: f"{active[i]['name']} ({i})",
                         key="doctor_id", on_change=lambda: st.session_state.pop("idx", None))
doctor = active[doctor_id]

messages, schedule, setup = st.tabs(["Messages", "Schedule and leave", "Clinic setup"])
with messages:
    messages_tab()
with schedule:
    schedule_tab()
with setup:
    setup_tab()
