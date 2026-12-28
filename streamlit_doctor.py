"""
Doctor and clinic staff dashboard:
    streamlit run streamlit_doctor.py --server.port 8502

Tabs: messages (left: the queue, one at a time, most urgent first; right: what
this doctor already answered), appointments, leave, doctors and departments.
"""
from datetime import date, datetime

import requests
import streamlit as st

from app.config import get_settings

settings = get_settings()
API = settings.backend_base_url

st.set_page_config(page_title="Doctor Dashboard", page_icon="👩‍⚕️", layout="wide")
st.title("👩‍⚕️ Doctor Dashboard")
# st.text shows messages exactly as typed (no Markdown), but doesn't wrap by itself.
st.markdown("<style>[data-testid='stText'] * {white-space: pre-wrap; overflow-wrap: anywhere; "
            "font-family: inherit}</style>", unsafe_allow_html=True)

# Set before a rerun, shown after it: anything drawn just before is wiped.
# The container is always there, or the page below would shift and the tabs would reset.
with st.container():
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


# --- Lists: every page where something can be added looks the same ------------

def list_header(title: str, add_help: str, dialog) -> None:
    """Heading on the left, a plus button on the right that opens the pop-up."""
    heading, add = st.columns([12, 1], vertical_alignment="center")
    heading.subheader(title)
    if add.button("➕", key=f"add_{title}", help=add_help):
        dialog()


def list_item(title: str, detail: str = "", **buttons: str) -> str | None:
    """One row; buttons are given as key=label. Returns the key of the one pressed."""
    pressed = None
    with st.container(border=True):
        left, *right = st.columns([12, *[2] * len(buttons)], vertical_alignment="center")
        left.markdown(title)
        if detail:
            left.text(detail)
        for column, (key, label) in zip(right, buttons.items()):
            if column.button(label, key=key, use_container_width=True):
                pressed = key
    return pressed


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
            if m.get("search_query"):
                st.text(f"Understood as: {m['search_query']}")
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


# --- Appointments and leave --------------------------------------------------

def load_appointments() -> list[dict]:
    try:
        return call("GET", f"/doctors/{doctor_id}/appointments")
    except requests.RequestException as e:
        st.error(explain(e))
        return []


def show_conflicts(appointments: list[dict]) -> None:
    conflicts = [a for a in appointments if a["conflict"]]
    if conflicts:
        st.error(f"{len(conflicts)} booked appointment(s) fall on leave or outside clinic hours. "
                 "They are still booked: please contact the patients.")
        for a in conflicts:
            st.text(f"⚠️ {local(a['start']):%a %d %b %Y, %H:%M}  {a['patient_id']}")


def appointments_tab() -> None:
    st.subheader("Upcoming appointments")
    appointments = load_appointments()
    show_conflicts(appointments)
    fine = [a for a in appointments if not a["conflict"]]
    for a in fine:
        st.text(f"{local(a['start']):%a %d %b %Y, %H:%M}  {a['patient_id']}")
    if not appointments:
        st.caption("None.")


@st.dialog("Apply for leave")
def leave_dialog() -> None:
    with st.form(f"leave_{doctor_id}", border=False):
        first = st.date_input("First day", value=date.today())
        last = st.date_input("Last day", value=None, help="Leave empty for a single day")
        reason = st.text_input("Reason (never shown to patients)", max_chars=200)
        if st.form_submit_button("Apply", type="primary"):
            save("Leave added.", "POST", f"/doctors/{doctor_id}/time-off",
                 json={"start_date": str(first), "end_date": str(last or first), "reason": reason})


def leave_tab() -> None:
    list_header("Leave", "Apply for leave", leave_dialog)
    show_conflicts(load_appointments())
    today = datetime.now(settings.tz).date()
    current = sorted((t for t in doctor["time_off"] if date.fromisoformat(t["end_date"]) >= today),
                     key=lambda t: t["start_date"])
    if not current:
        st.info("No leave applied.")
    for t in current:
        first, last = date.fromisoformat(t["start_date"]), date.fromisoformat(t["end_date"])
        days = (last - first).days + 1
        title = (f"**{first:%a %d %b %Y}**" + (f" to **{last:%a %d %b %Y}**" if days > 1 else "")
                 + f" · {days} day{'s' if days > 1 else ''}")
        if list_item(title, t["reason"], **{f"leave_{t['time_off_id']}": "Remove"}):
            save("Leave removed.", "DELETE", f"/doctors/{doctor_id}/time-off/{t['time_off_id']}")


# --- Doctors and departments -------------------------------------------------

def doctor_form(old: dict | None = None) -> None:
    names = {d["department_id"]: d["name"] for d in departments}
    if not names:
        st.info("Add a department first.")
        return
    old = old or {"doctor_id": "", "name": "", "department_id": next(iter(names)), "profile": ""}
    with st.form(f"doctor_{old['doctor_id']}", border=False):
        name = st.text_input("Name", value=old["name"], placeholder="e.g. Asha Menon")
        department = st.selectbox("Department", list(names), format_func=names.get,
                                  index=list(names).index(old["department_id"]))
        profile = st.text_input("Short profile", value=old["profile"], placeholder="e.g. Eye specialist")
        if st.form_submit_button("Save", type="primary"):
            method, path = ("PUT", f"/doctors/{old['doctor_id']}") if old["doctor_id"] else ("POST", "/doctors")
            save("Doctor saved.", method, path,
                 json={"name": name, "department_id": department, "profile": profile})


def doctors_tab() -> None:
    list_header("Doctors", "Add a doctor", st.dialog("Add a doctor")(doctor_form))
    names = {d["department_id"]: d["name"] for d in departments}
    for d in all_doctors:
        i, state = d["doctor_id"], "" if d["active"] else " · inactive"
        pressed = list_item(
            f"**{d['name']}** ({i}) · {names.get(d['department_id'], '?')}{state}", d["profile"],
            **{f"edit_{i}": "Edit", f"active_{i}": "Deactivate" if d["active"] else "Activate"})
        if pressed == f"edit_{i}":
            st.dialog("Edit doctor")(doctor_form)(d)
        elif pressed:
            save("Saved.", "PUT", f"/doctors/{i}/active/{str(not d['active']).lower()}")


@st.dialog("Add a department")
def department_dialog() -> None:
    with st.form("department", border=False):
        name = st.text_input("Name", placeholder="e.g. Eye Care")
        description = st.text_input("What it treats")
        keywords = st.text_input("Words patients use, separated by commas", placeholder="eye, vision, glasses")
        if st.form_submit_button("Save", type="primary"):
            save("Department added.", "POST", "/departments", json={
                "name": name, "description": description,
                "keywords": [k.strip() for k in keywords.split(",") if k.strip()]})


def departments_tab() -> None:
    list_header("Departments", "Add a department", department_dialog)
    for d in departments:
        working = [x["name"] for x in active.values() if x["department_id"] == d["department_id"]]
        list_item(f"**{d['name']}** · {', '.join(working) or 'no doctors yet'}", d["description"])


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

PAGES = {"Messages": messages_tab, "Appointments": appointments_tab, "Leave": leave_tab,
         "Doctors": doctors_tab, "Departments": departments_tab}
for tab, show in zip(st.tabs(list(PAGES)), PAGES.values()):
    with tab:
        show()
