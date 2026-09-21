"""
Patient chat UI. Run with:
    streamlit run streamlit_patient.py
"""
import time

import requests
import streamlit as st

from app.config import get_settings

settings = get_settings()
API_BASE = settings.backend_base_url

st.set_page_config(page_title="Clinic Patient Portal", page_icon="🏥")
st.title("🏥 Clinic Patient Portal")

patient_id = st.text_input("Patient ID", value="P001", help="Try P001, P002, or P003 (seeded demo patients)")

status_labels = {
    "PENDING": "⏳ Processing...",
    "AUTO_SENT": "✅ Answered",
    "HITL_PENDING": "👩‍⚕️ With Dr. Sharma for review",
    "HITL_RESOLVED": "✅ Answered by Dr. Sharma",
}


def send_message(patient_id: str, text: str) -> None:
    resp = requests.post(f"{API_BASE}/messages", json={"patient_id": patient_id, "text": text})
    resp.raise_for_status()


def fetch_messages(patient_id: str) -> list[dict]:
    resp = requests.get(f"{API_BASE}/messages/{patient_id}")
    resp.raise_for_status()
    return resp.json()


with st.form("send_message_form", clear_on_submit=True):
    text = st.text_area("Message the clinic", placeholder="e.g. What are your clinic timings?")
    submitted = st.form_submit_button("Send")
    if submitted and text.strip():
        try:
            send_message(patient_id, text.strip())
            st.success("Message sent.")
        except requests.RequestException as e:
            st.error(f"Failed to send: {e}")

st.divider()
st.subheader("Conversation history")

auto_refresh = st.checkbox("Auto-refresh every 5s (for pending messages)", value=True)

try:
    messages = fetch_messages(patient_id)
except requests.RequestException as e:
    messages = []
    st.error(f"Could not load messages: {e}")

has_pending = False
for m in messages:
    status = m.get("status", "PENDING")
    if status in ("PENDING", "HITL_PENDING"):
        has_pending = True

    with st.chat_message("user"):
        st.write(m["text"])
    with st.chat_message("assistant"):
        st.caption(status_labels.get(status, status))
        if m.get("final_response"):
            st.write(m["final_response"])
        else:
            st.write("_Waiting for a response..._")

if auto_refresh and has_pending:
    time.sleep(5)
    st.rerun()
