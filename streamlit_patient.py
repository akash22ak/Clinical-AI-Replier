"""
Patient chat UI:
    streamlit run streamlit_patient.py
"""
from datetime import datetime

import requests
import streamlit as st

from app.config import get_settings

settings = get_settings()
API = settings.backend_base_url

st.set_page_config(page_title="Clinic Patient Portal", page_icon="🏥")
st.title("🏥 Clinic Patient Portal")
# st.text shows messages exactly as typed (no Markdown), but doesn't wrap by itself.
st.markdown("<style>[data-testid='stText'] * {white-space: pre-wrap; overflow-wrap: anywhere; "
            "font-family: inherit}</style>", unsafe_allow_html=True)

patient_id = st.text_input("Patient ID", value="P001", help="Demo patients: P001, P002, P003").strip()


def call(method: str, path: str, **kwargs):
    r = requests.request(method, f"{API}{path}", timeout=10, **kwargs)
    r.raise_for_status()
    return r.json()


def local(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(settings.tz)


def preference_form() -> None:
    """Suggested first when an appointment request doesn't say who to see."""
    doctors, departments = call("GET", "/doctors"), call("GET", "/departments")
    saved = call("GET", f"/patients/{patient_id}/preference")
    choices = {(None, None): "No preference"}
    choices |= {(None, d["department_id"]): f"Any {d['name']} doctor" for d in departments}
    choices |= {(d["doctor_id"], None): f"{d['name']} ({d['department_name']})" for d in doctors}
    keys = list(choices)
    current = (saved["doctor_id"], saved["department_id"])
    picked = st.selectbox(
        "Preferred doctor or department", keys, format_func=choices.get,
        index=keys.index(current) if current in keys else 0, key=f"preference_{patient_id}")
    if st.button("Save preference"):
        call("PUT", f"/patients/{patient_id}/preference",
             json={"doctor_id": picked[0], "department_id": picked[1]})
        st.success("Saved.")
    if doctors:
        st.caption(f"All doctors: {doctors[0]['hours']}")
    for d in doctors:
        st.caption(f"**{d['name']}**, {d['department_name']}: {d['profile']}")


if patient_id:
    with st.expander("Our doctors and my preference"):
        try:
            preference_form()
        except requests.RequestException as e:
            st.error(f"Could not load doctors: {e}")

with st.form("send_message_form", clear_on_submit=True):
    text = st.text_area("Message the clinic", max_chars=2000,
                        placeholder="e.g. I'd like to see Dr. Rao tomorrow at 2 PM")
    if st.form_submit_button("Send") and text.strip():
        try:
            call("POST", "/messages", json={"patient_id": patient_id, "text": text.strip()})
            st.success("Message sent.")
        except requests.RequestException as e:
            st.error(f"Failed to send: {e}")

st.divider()
st.subheader("Conversation history")
st.caption("Newest first")


def answer_offer(message_id: str, accept: bool, option: int = 0) -> None:
    try:
        call("POST", f"/messages/{message_id}/proposal",
             json={"patient_id": patient_id, "accept": accept, "option": option})
    except requests.HTTPError as e:
        if e.response.status_code != 409:  # 409: already answered; the refresh shows how
            st.session_state["offer_error"] = f"Server error ({e.response.status_code})."
    except requests.RequestException as e:
        st.session_state["offer_error"] = f"Could not send your answer: {e}"


def send_choice(text: str) -> None:
    """A suggested answer is sent as the patient's own message, word for word."""
    try:
        call("POST", "/messages", json={"patient_id": patient_id, "text": text})
    except requests.RequestException as e:
        st.session_state["offer_error"] = f"Could not send your answer: {e}"


def status_label(m: dict) -> str:
    doctor = m.get("assigned_doctor_name") or "a doctor"
    return {
        "PENDING": "⏳ Processing...",
        "AUTO_SENT": "✅ Answered",
        "HITL_PENDING": f"👩‍⚕️ With {doctor} for review",
        "HITL_RESOLVED": f"✅ Answered by {doctor}",
    }.get(m["status"], m["status"])


def show_offer(message_id: str, offer: dict) -> None:
    if offer["status"] == "PROCESSING":
        st.caption("⏳ Working on it...")
    if offer["status"] != "PENDING":
        return
    for i, label in enumerate(offer["labels"]):
        st.button(label, key=f"yes_{message_id}_{i}", type="primary",
                  on_click=answer_offer, args=(message_id, True, i))
    st.button("No, thanks", key=f"no_{message_id}", on_click=answer_offer, args=(message_id, False))


def entries(m: dict) -> list[tuple]:
    """Everything said in this exchange as (time, kind, message, text). The number keeps equal times in order."""
    asked = local(m["created_at"])
    found = [((asked, 0), "message", m, m["text"]),
             ((local(m["answered_at"]) if m.get("answered_at") else asked, 1), "reply", m, "")]
    return found + [((local(f["at"]), i), f["sender"], m, f["text"]) for i, f in enumerate(m["follow_ups"], 2)]


def show_reply(m: dict, latest: bool) -> None:
    st.caption(status_label(m))
    if m.get("patient_notice") and m.get("final_response"):
        st.error(m["patient_notice"], icon="🚨")
    st.write(m.get("final_response") or "_Waiting for a response..._")
    if m.get("proposal"):
        show_offer(m["message_id"], m["proposal"])
    if latest:  # an older question has been answered or dropped
        for i, choice in enumerate(m["choices"]):
            st.button(choice, key=f"choice_{m['message_id']}_{i}", on_click=send_choice, args=(choice,))


# Newest first, like the message box above it. Only this section refreshes, so typing a new message is never interrupted.
@st.fragment(run_every="5s")
def history() -> None:
    if error := st.session_state.pop("offer_error", None):
        st.error(error)
    try:
        messages = call("GET", f"/messages/{patient_id}")
    except requests.RequestException as e:
        st.error(f"Could not load messages: {e}")
        return
    for m in messages:
        if m.get("patient_notice") and not m.get("final_response"):
            st.error(m["patient_notice"], icon="🚨")  # on top until a doctor has answered
    chat = sorted((e for m in messages for e in entries(m)), key=lambda e: e[0], reverse=True)
    for position, (at, kind, m, text) in enumerate(chat):
        with st.chat_message("user" if kind in ("message", "PATIENT") else "assistant"):
            if kind != "reply":
                st.text(text)
            else:
                show_reply(m, latest=m is messages[0])
                before = chat[position + 1][2] if position + 1 < len(chat) else m
                if before is not m:  # a doctor answered after the chat had moved on
                    st.caption("In reply to:")
                    st.text(m["text"] if len(m["text"]) <= 100 else m["text"][:100] + "...")
            st.caption(f"{at[0]:%d %b, %H:%M}")


if patient_id:
    history()
