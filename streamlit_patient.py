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

STATUS_LABELS = {
    "PENDING": "⏳ Processing...",
    "AUTO_SENT": "✅ Answered",
    "HITL_PENDING": f"👩‍⚕️ With {settings.doctor_name} for review",
    "HITL_RESOLVED": f"✅ Answered by {settings.doctor_name}",
}
CONFIRM_LABELS = {
    "BOOK": "Book this time",
    "RESCHEDULE": "Move my appointment",
    "CANCEL": "Cancel my appointment",
}

st.set_page_config(page_title="Clinic Patient Portal", page_icon="🏥")
st.title("🏥 Clinic Patient Portal")

patient_id = st.text_input("Patient ID", value="P001", help="Demo patients: P001, P002, P003").strip()

with st.form("send_message_form", clear_on_submit=True):
    text = st.text_area("Message the clinic", placeholder="e.g. What are your clinic timings?",
                        max_chars=2000)
    if st.form_submit_button("Send") and text.strip():
        try:
            r = requests.post(f"{API}/messages", timeout=10,
                              json={"patient_id": patient_id, "text": text.strip()})
            r.raise_for_status()
            st.success("Message sent.")
        except requests.RequestException as e:
            st.error(f"Failed to send: {e}")

st.divider()
st.subheader("Conversation history")


def answer_offer(message_id: str, accept: bool) -> None:
    try:
        r = requests.post(f"{API}/messages/{message_id}/proposal", timeout=10,
                          json={"patient_id": patient_id, "accept": accept})
        if r.status_code != 409:  # 409: already answered; the refresh shows how
            r.raise_for_status()
    except requests.RequestException as e:
        st.session_state["offer_error"] = f"Could not send your answer: {e}"


def show_offer(message_id: str, offer: dict) -> None:
    if offer["status"] == "PENDING":
        yes, no = st.columns(2)
        yes.button(CONFIRM_LABELS[offer["action"]], key=f"yes_{message_id}", type="primary",
                   on_click=answer_offer, args=(message_id, True))
        no.button("No, thanks", key=f"no_{message_id}",
                  on_click=answer_offer, args=(message_id, False))
    elif offer.get("outcome"):
        {"CONFIRMED": st.success, "FAILED": st.warning}.get(offer["status"], st.info)(offer["outcome"])


# Only this section refreshes, so typing a new message is never interrupted.
@st.fragment(run_every="5s")
def history() -> None:
    if error := st.session_state.pop("offer_error", None):
        st.error(error)
    try:
        r = requests.get(f"{API}/messages/{patient_id}", timeout=10)
        r.raise_for_status()
    except requests.RequestException as e:
        st.error(f"Could not load messages: {e}")
        return
    for m in r.json():
        with st.chat_message("user"):
            st.text(m["text"])
            sent = datetime.fromisoformat(m["created_at"]).astimezone(settings.tz)
            st.caption(f"{sent:%d %b, %H:%M}")
        with st.chat_message("assistant"):
            st.caption(STATUS_LABELS.get(m["status"], m["status"]))
            if m.get("patient_notice"):
                st.error(m["patient_notice"], icon="🚨")
            st.write(m.get("final_response") or "_Waiting for a response..._")
            if m.get("proposal"):
                show_offer(m["message_id"], m["proposal"])


if patient_id:
    history()
