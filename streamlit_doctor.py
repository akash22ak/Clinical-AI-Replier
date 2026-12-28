"""
Staff page:
    streamlit run streamlit_doctor.py --server.port 8502

Doctors see their messages (left: the queue, one at a time, most urgent first;
right: what they already answered), appointments and leave. Admins run the
clinic: doctors, departments, leave, patients, logins, review rules, activity.
"""
from datetime import date, datetime

import requests
import streamlit as st

from app.ui import call, dialog, explain, fetch, local, require_login, settings, show_failure

st.set_page_config(page_title="Clinic Staff", page_icon="👩‍⚕️", layout="wide")
# st.text shows messages exactly as typed (no Markdown), but doesn't wrap by itself.
st.markdown("<style>[data-testid='stText'] * {white-space: pre-wrap; overflow-wrap: anywhere; "
            "font-family: inherit}</style>", unsafe_allow_html=True)
user = require_login("👩‍⚕️ Clinic Staff", ("DOCTOR", "ADMIN"),
                     "This is the staff page. Patients sign in on the patient page.")

# Set before a rerun, shown after it: anything drawn just before is wiped.
# The container is always there, or the page below would shift and the tabs would reset.
with st.container():
    if flash := st.session_state.pop("flash", None):
        getattr(st, flash[0])(flash[1])


def save(done: str, method: str, path: str, **kwargs) -> None:
    """Make a change, then reload with a confirmation; on failure say why."""
    try:
        call(method, path, **kwargs)
    except requests.RequestException as e:
        show_failure(e)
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

PRIORITY = {"URGENT": "🔴 Urgent", "SOON": "🟠 Soon", "ROUTINE": "🟢 Routine"}
REJECT_REASONS = ["Wrong information", "Not safe to send", "Doesn't answer the question",
                  "Unclear or wrong tone", "Other"]


@st.cache_data(max_entries=40, show_spinner=False)  # files never change
def file_content(username: str, file_id: str) -> bytes:
    """The username is part of the key: this cache is shared by everyone who uses the page."""
    return fetch("GET", f"/files/{file_id}", timeout=30).content


def show_patient_message(m: dict, place: str) -> None:
    st.text(m["text"] or "(no text, only a file)")
    for f in m["attachments"]:
        try:
            data = file_content(user["username"], f["file_id"])
        except requests.RequestException as e:
            st.error(f"{f['name']} could not be loaded. {explain(e)}")
            continue
        if f["content_type"].startswith("image/"):
            try:
                st.image(data, width=360)
            except Exception:  # a damaged picture must not break the page
                st.caption("This picture can't be shown.")
        st.download_button(f"📎 {f['name']}", data, file_name=f["name"], mime=f["content_type"],
                           key=f"{place}_{f['file_id']}")


def health_record(mid: str) -> None:
    """Loaded only when asked for, and once: every look is in the activity log."""
    if st.button("🩺 Show health record", key=f"record_{mid}"):
        try:
            st.session_state["record"] = (mid, call("GET", f"/doctor/health-record/{mid}"))
        except requests.RequestException as e:
            show_failure(e)
    shown_for, r = st.session_state.get("record", (None, None))
    if shown_for != mid:
        return
    with st.container(border=True):
        st.markdown("**Health record** (from the external system)")
        st.text(f"{r['name']}, born {r['dob']}")
        for title, key in (("⚠️ Allergies", "allergies"), ("Medicines", "medications"), ("Conditions", "conditions")):
            st.text(f"{title}: {', '.join(r[key]) or 'nothing recorded'}")
        if r["incomplete"]:
            st.warning("This is not the whole record. Please look in the health record system.")


def move(step: int) -> None:
    st.session_state["idx"] = st.session_state.get("idx", 0) + step


def submit(message_id: str, text: str) -> None:
    try:
        call("POST", f"/doctor/respond/{message_id}",
             json={"final_response": text})
        st.session_state["flash"] = ("success", "Sent.")
    except requests.RequestException as e:
        if e.response is None or e.response.status_code != 409:
            show_failure(e, "Nothing was sent.")
            return
        st.session_state["flash"] = ("warning", explain(e))
    st.rerun()


@dialog("Reject the draft")
def reject_dialog(mid: str) -> None:
    st.caption("The draft is thrown away. The message stays here until you write an answer.")
    with st.form(f"reject_{mid}", border=False):
        why = st.selectbox("What is wrong with it?", REJECT_REASONS)
        note = st.text_input("Details (optional)", max_chars=200)
        if st.form_submit_button("Reject draft", type="primary"):
            save("Draft rejected. Please write your own answer.", "POST", f"/doctor/reject/{mid}",
                 json={"reason": f"{why}: {note.strip()}" if note.strip() else why})


@dialog("Escalate this message")
def escalate_dialog(mid: str) -> None:
    st.caption("It becomes urgent: first in the queue of every doctor in the same department, until one of them "
               "answers it. If no colleague is there today, every doctor sees it.")
    with st.form(f"escalate_{mid}", border=False):
        reason = st.text_input("Why is it urgent?", max_chars=300)
        warn = st.checkbox("Show the patient the emergency notice now", value=True)
        if st.form_submit_button("Make it urgent", type="primary"):
            if reason.strip():
                save("Escalated.", "POST", f"/doctor/escalate/{mid}",
                     json={"reason": reason, "warn_patient": warn})
            else:
                st.error("Please say why, so your colleagues understand.")


@dialog("Hand over to a colleague")
def assign_dialog(m: dict) -> None:
    names = {d["department_id"]: d["name"] for d in departments}
    others = {i: f"{d['name']} ({names.get(d['department_id'], '?')})" for i, d in active.items()
              if i not in (doctor_id, m.get("assigned_doctor_id"))}
    if not others:
        st.info("There is nobody else to hand over to.")
        return
    with st.form(f"assign_{m['message_id']}", border=False):
        to = st.selectbox("Doctor", list(others), format_func=others.get)
        note = st.text_input("Note for the doctor (optional)", max_chars=300)
        if st.form_submit_button("Hand over", type="primary"):
            save(f"Handed over to {active[to]['name']}.", "POST", f"/doctor/assign/{m['message_id']}",
                 json={"to_doctor_id": to, "note": note})


def review_line(e: dict) -> str:
    """One step of the review, for the doctors."""
    did = {"APPROVE": "approved the draft", "EDIT": "wrote the answer", "REJECT": "rejected the draft",
           "ESCALATE": f"escalated this to {e.get('to_name') or 'every doctor'}", "ASSIGN": f"handed this to {e.get('to_name') or 'everyone'}"}[e["action"]]
    return f"{local(e['at']):%d %b, %H:%M} · {e['by_name']} {did}" + (f": {e['note']}" if e["note"] else "")


def load_queue() -> list[dict] | None:
    try:
        return call("GET", "/doctor/queue")
    except requests.RequestException as e:
        show_failure(e, "Could not load the queue.")
        return None


# Only this line refreshes by itself: reloading the queue would interrupt typing.
@st.fragment(run_every="15s")
def new_message_alert(known: list[str]) -> None:
    try:
        new = [m for m in call("GET", "/doctor/queue")
               if m["message_id"] not in known]
    except requests.RequestException:
        return  # the next refresh says what is wrong
    if new:
        urgent = sum(m["priority"] == "URGENT" for m in new)
        st.info(f"{len(new)} new in your queue" + (f", **{urgent} urgent**" if urgent else "")
                + ". Press Refresh to see them.", icon="🔔")


def queue_section(queue: list[dict]) -> None:
    if not queue:
        st.info("No messages waiting for review.")
        return
    urgent, late = sum(m["priority"] == "URGENT" for m in queue), sum(m["overdue"] for m in queue)
    st.caption(f"{len(queue)} waiting" + (f" · {urgent} urgent" if urgent else "") + (f" · {late} overdue" if late else ""))

    idx = st.session_state["idx"] = min(max(st.session_state.get("idx", 0), 0), len(queue) - 1)
    m = queue[idx]
    mid = m["message_id"]

    back, label, skip = st.columns([1, 2, 1])
    back.button("← Back", on_click=move, args=(-1,), disabled=idx == 0)
    label.markdown(f"**Message {idx + 1} of {len(queue)}**")
    skip.button("Skip →", on_click=move, args=(1,), disabled=idx == len(queue) - 1)

    with st.container(border=True):
        due = f"answer by {local(m['due_at']):%a %d %b, %H:%M}"
        st.markdown(f"**{PRIORITY[m['priority']]}** · " + (f"⏰ **Overdue**, {due}" if m["overdue"] else due))
        # A message that failed before classification has no risk or confidence.
        confidence = m.get("risk_confidence")
        risk = m.get("risk") or "not assessed"
        risk += f" ({confidence:.2f})" if confidence is not None else ""
        st.markdown(f"**Patient:** {m['patient_id']} | **Intent:** {m.get('intent') or 'not assessed'}"
                    f" | **Risk:** {risk}")
        if m.get("assigned_doctor_id") != doctor_id:
            info, take = st.columns([3, 1], vertical_alignment="center")
            info.info(f"Assigned to {m.get('assigned_doctor_name') or 'no one'}. " + (
                "It was escalated to your department." if m["shared_with"] == "DEPARTMENT" else
                "Emergencies, overdue and unassigned messages are shown to every doctor."))
            if take.button("Take over", key=f"take_{mid}", use_container_width=True):
                save("This message is now yours.", "POST", f"/doctor/assign/{mid}",
                     json={"to_doctor_id": doctor_id})
        st.warning(f"**Why this needs a doctor:** {m.get('hitl_reason') or 'not recorded'}")
        for e in m["review_history"]:
            st.text(review_line(e))
        st.markdown("**Patient message**")
        show_patient_message(m, "queue")
        health_record(mid)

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

        draft = m.get("draft_response") or ""
        # A new key once the draft is rejected, or the box would keep the old text.
        text = st.text_area("Response to send", value=draft, height=150, max_chars=2000,
                            key=f"resp_{mid}" + ("" if draft else "_own"))
        if m.get("proposal"):
            st.caption("Sent unchanged, the patient can confirm this appointment offer. "
                       "Editing the text removes the offer.")
        if st.button("✅ Approve & send" if draft else "✅ Send answer", key=f"send_{mid}", type="primary",
                       disabled=not text.strip(), use_container_width=True):
            submit(mid, text)
        reject, up, over = st.columns(3)
        if reject.button("Reject", key=f"reject_{mid}", disabled=not draft, use_container_width=True,
                         help="Throw this draft away and write your own answer"):
            reject_dialog(mid)
        if up.button("Escalate", key=f"escalate_{mid}", disabled=m["priority"] == "URGENT",
                     use_container_width=True, help="Make it urgent for the whole department"):
            escalate_dialog(mid)
        if over.button("Hand over", key=f"assign_{mid}", use_container_width=True, help="Give it to another doctor"):
            assign_dialog(m)


# --- Answered messages -------------------------------------------------------

def answered_section() -> None:
    try:
        answered = call("GET", "/doctor/answered")
    except requests.RequestException as e:
        show_failure(e, "Could not load answered messages.")
        return
    if not answered:
        st.info("Messages you answer will appear here.")
        return
    st.caption(f"{len(answered)} answered, latest first" + (" (latest 50)" if len(answered) == 50 else ""))
    for m in answered:
        when = local(m["status_history"][-1]["at"])
        with st.expander(f"✅ {when:%d %b, %H:%M} · {m['patient_id']}"):
            st.caption(f"Patient message, {local(m['created_at']):%d %b, %H:%M}")
            show_patient_message(m, "answered")
            st.caption("Your answer" + (" (you edited the AI draft)" if m["edited"] and m.get("draft_response") else ""))
            st.text(m["final_response"])
            for e in m["review_history"][:-1]:  # the last step is the answer itself
                st.caption(review_line(e))
            for f in m["follow_ups"]:  # the patient's reply to an appointment offer
                st.caption(f"{'Patient' if f['sender'] == 'PATIENT' else 'Clinic'}, {local(f['at']):%d %b, %H:%M}")
                st.text(f["text"])


def messages_tab() -> None:
    st.button("🔄 Refresh")
    queue = load_queue()
    if queue is not None:
        new_message_alert([m["message_id"] for m in queue])
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("📥 In queue")
        if queue is not None:
            queue_section(queue)
    with right:
        st.subheader("✅ Answered")
        answered_section()


# --- Appointments and leave --------------------------------------------------

def load_appointments(doctor_id: str) -> list[dict]:
    try:
        return call("GET", f"/doctors/{doctor_id}/appointments")
    except requests.RequestException as e:
        show_failure(e)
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
    appointments = load_appointments(doctor_id)
    show_conflicts(appointments)
    fine = [a for a in appointments if not a["conflict"]]
    for a in fine:
        st.text(f"{local(a['start']):%a %d %b %Y, %H:%M}  {a['patient_id']}")
    if not appointments:
        st.caption("None.")


@dialog("Apply for leave")
def leave_dialog(doctor_id: str) -> None:
    with st.form(f"leave_{doctor_id}", border=False):
        first = st.date_input("First day", value=date.today())
        last = st.date_input("Last day", value=None, help="Leave empty for a single day")
        reason = st.text_input("Reason (never shown to patients)", max_chars=200)
        if st.form_submit_button("Apply", type="primary"):
            save("Leave added.", "POST", f"/doctors/{doctor_id}/time-off",
                 json={"start_date": str(first), "end_date": str(last or first), "reason": reason})


def leave_tab() -> None:
    doctor_id = user["person_id"]
    if user["role"] == "ADMIN":
        doctor_id = st.selectbox("Doctor", list(active), format_func=lambda i: f"{active[i]['name']} ({i})")
        if not doctor_id:
            return
    doctor = active[doctor_id]
    list_header("Leave", "Apply for leave", lambda: leave_dialog(doctor_id))
    show_conflicts(load_appointments(doctor_id))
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
    list_header("Doctors", "Add a doctor", dialog("Add a doctor")(doctor_form))
    names = {d["department_id"]: d["name"] for d in departments}
    for d in all_doctors:
        i, state = d["doctor_id"], "" if d["active"] else " · inactive"
        pressed = list_item(
            f"**{d['name']}** ({i}) · {names.get(d['department_id'], '?')}{state}", d["profile"],
            **{f"edit_{i}": "Edit", f"active_{i}": "Deactivate" if d["active"] else "Activate"})
        if pressed == f"edit_{i}":
            dialog("Edit doctor")(doctor_form)(d)
        elif pressed:
            save("Saved.", "PUT", f"/doctors/{i}/active/{str(not d['active']).lower()}")


@dialog("Add a department")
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


# --- Review rules -------------------------------------------------------------

KINDS = {"SCHEDULING": "Bookings and changes", "CANCELLATION": "Cancellations",
         "CLINIC_INFORMATION": "Questions about the clinic", "GENERAL_QUERY": "Greetings and thanks"}


def rules_tab() -> None:
    st.subheader("Review rules")
    try:
        rules = call("GET", "/review-rules")
    except requests.RequestException as e:
        show_failure(e)
        return
    st.info("These always go to a doctor and can't be switched off: refills, medicine questions, symptoms, medical "
            "advice, unclear messages, anything risky, and answers the AI isn't sure about.")
    with st.form("rules"):
        kinds = st.multiselect("Also send these to a doctor", list(KINDS), default=rules["review_intents"],
                               format_func=KINDS.get, help="Choose all four to pause automatic replies.")
        st.markdown("**Time to answer**")
        urgent, soon, routine = st.columns(3)
        minutes = urgent.number_input("🔴 Urgent (minutes)", 1, 1440, rules["urgent_minutes"])
        hours = soon.number_input("🟠 Soon (clinic hours)", 0.5, 168.0, rules["soon_minutes"] / 60, 0.5)
        longest = routine.number_input("🟢 Routine (clinic hours)", 0.5, 168.0, rules["routine_minutes"] / 60, 0.5)
        st.caption("Clinic hours leave out nights and lunch. The queue shows the earliest deadline first.")
        share = st.checkbox("Show overdue messages to every doctor", value=rules["share_overdue"])
        if st.form_submit_button("Update rules", type="primary"):
            save("Review rules saved.", "PUT", "/review-rules", json={
                "review_intents": kinds, "urgent_minutes": minutes, "soon_minutes": round(hours * 60),
                "routine_minutes": round(longest * 60), "share_overdue": share})
    st.caption(f"Confidence limits: intent {settings.intent_hitl_min_confidence}, risk "
               f"{settings.risk_hitl_min_confidence}. Change them in the .env file.")


# --- Patients and logins -----------------------------------------------------

@dialog("Add a patient")
def patient_dialog() -> None:
    with st.form("patient", border=False):
        name = st.text_input("Full name", max_chars=80)
        dob = st.date_input("Date of birth", value=None, min_value=date(1900, 1, 1), max_value=date.today())
        if st.form_submit_button("Save", type="primary"):
            if name.strip() and dob:
                save("Patient added. You can create a login for them now.", "POST", "/patients",
                     json={"name": name, "dob": str(dob)})
            else:
                st.error("Please fill in both.")


@dialog("Health record")
def link_dialog(p: dict) -> None:
    st.caption("The patient's ID in the external health record system. It is linked only if the name and "
               "date of birth match. Leave it empty to remove the link.")
    with st.form("link", border=False):
        ehr_id = st.text_input("Record ID", value=p["ehr_id"] or "", max_chars=64)
        if st.form_submit_button("Save", type="primary"):
            save("Saved.", "PUT", f"/patients/{p['patient_id']}/health-record", json={"ehr_id": ehr_id})


def patients_tab() -> None:
    list_header("Patients", "Add a patient", patient_dialog)
    for p in call("GET", "/patients"):
        detail = " · ".join(filter(None, (p["phone"], p["email"], p["ehr_id"] and f"Health record: {p['ehr_id']}")))
        if list_item(f"**{p['name']}** ({p['patient_id']}) · born {p['dob']}", detail,
                     **{f"link_{p['patient_id']}": "Health record"}):
            link_dialog(p)


ROLES = {"PATIENT": "Patient", "DOCTOR": "Doctor", "ADMIN": "Admin"}


def new_login(path: str, **kwargs) -> None:
    """Shows the password on the page, as it can't be read again later."""
    try:
        made = call("POST", path, **kwargs)
    except requests.RequestException as e:
        show_failure(e)
        return
    st.session_state["flash"] = ("success", f"Username `{made['username']}`, password `{made['password']}`. Write it "
                                 "down now: it is shown only once. They choose their own when they sign in.")
    st.rerun()


@dialog("Create a login")
def login_dialog(people: list[dict]) -> None:
    names = {p["person_id"]: f"{p['name']} ({ROLES[p['role']]} {p['person_id']})" for p in people}
    who = st.selectbox("For", [*names, None], format_func=lambda i: names.get(i, "A new admin"))
    with st.form("login", border=False):
        name = st.text_input("Name", max_chars=80) if who is None else ""
        username = st.text_input("Username", max_chars=40, help="Letters, digits, dots, hyphens")
        if st.form_submit_button("Create", type="primary"):
            role = next((p["role"] for p in people if p["person_id"] == who), "ADMIN")
            new_login("/accounts", json={"role": role, "username": username, "person_id": who, "name": name})


def logins_tab() -> None:
    found = call("GET", "/accounts")
    list_header("Logins", "Create a login", lambda: login_dialog(found["without_login"]))
    if found["without_login"]:
        st.caption(f"{len(found['without_login'])} doctors and patients have no login yet.")
    for a in found["accounts"]:
        name, state = a["username"], "" if a["active"] else " · switched off"
        seen = f"last signed in {local(a['last_login_at']):%d %b %Y, %H:%M}" if a["last_login_at"] else "never signed in"
        person = f" {a['person_id']}" if a["person_id"] else ""
        buttons = {} if name == user["username"] else {  # their own password is in the profile menu
            f"reset_{name}": "New password", f"switch_{name}": "Switch off" if a["active"] else "Switch on"}
        pressed = list_item(f"**{name}** · {a['name']} · {ROLES[a['role']]}{person}{state}", seen, **buttons)
        if pressed == f"reset_{name}":
            new_login(f"/accounts/{name}/reset")
        elif pressed:
            save("Saved.", "PUT", f"/accounts/{name}/active/{str(not a['active']).lower()}")


# --- Activity and system -----------------------------------------------------

def activity_tab() -> None:
    st.subheader("Activity")
    st.caption("Who did what, latest first. Messages themselves are never shown here.")
    st.dataframe([{"Time": f"{local(a['at']):%d %b %Y, %H:%M:%S}", "Who": f"{a['name']} ({a['username']})",
                   "Role": ROLES.get(a["role"], ""), "Did": a["action"], "Record": a["target"],
                   "Result": "ok" if a["ok"] else "refused"} for a in call("GET", "/activity")],
                 use_container_width=True, hide_index=True)


STEPS = {"fetch_context": "Load the chat", "deidentify": "Hide names", "classify_intent_risk": "Understand the message",
         "appointment_lookup": "Find appointments", "rag_retrieve": "Search and draft", "validate": "Check the draft",
         "auto_finalize": "Approve automatically", "hitl_queue": "Send to a doctor", "persist": "Save"}


@st.fragment(run_every="10s")
def system_tab() -> None:
    st.subheader("System")
    try:
        s = call("GET", "/system")
        # On request only: it asks Ollama too, and waits for seconds if that is switched off.
        checks = call("GET", "/health", timeout=30)["checks"] if st.button("Check all connections") else {}
    except requests.RequestException as e:
        show_failure(e)
        return
    if not s["workers"]:
        st.error("No worker is running, so the AI doesn't answer. Restart the backend or run: python -m app.worker")
    for name, state in checks.items():
        (st.success if state == "ok" else st.error)(f"{name}: {state}")
    now = st.columns(4)
    now[0].metric("Waiting for the AI", s["waiting_for_ai"])
    now[1].metric("Longest wait", f"{s['longest_wait_seconds']:.0f} s")
    now[2].metric("With doctors", s["with_doctors"])
    now[3].metric("Overdue", s["overdue"])
    st.markdown("**Last 24 hours**")
    day = st.columns(4)
    day[0].metric("Messages", s["processed_today"])
    day[1].metric("Answered by the AI", s["answered_by_ai"])
    day[2].metric("Average time", "-" if s["average_seconds"] is None else f"{s['average_seconds']:.0f} s")
    busy, threads = (sum(w[k] for w in s["workers"]) for k in ("busy", "threads"))
    day[3].metric("Workers busy", f"{busy} of {threads}")
    if s["step_seconds"]:
        st.dataframe([{"Step": STEPS.get(n, n), "Average seconds": t} for n, t in s["step_seconds"].items()],
                     hide_index=True)


# --- Page --------------------------------------------------------------------

try:
    all_doctors, departments = call("GET", "/doctors/all"), call("GET", "/departments")
except requests.RequestException as e:
    show_failure(e)
    st.stop()
active = {d["doctor_id"]: d for d in all_doctors if d["active"]}
doctor_id = user["person_id"]  # None for an admin

if user["role"] == "ADMIN":
    PAGES = {"Doctors": doctors_tab, "Departments": departments_tab, "Leave": leave_tab, "Patients": patients_tab,
             "Logins": logins_tab, "Review rules": rules_tab, "Activity": activity_tab, "System": system_tab}
else:
    PAGES = {"Messages": messages_tab, "Appointments": appointments_tab, "Leave": leave_tab}
for tab, show in zip(st.tabs(list(PAGES)), PAGES.values()):
    with tab:
        try:
            show()
        except requests.RequestException as e:
            show_failure(e)
