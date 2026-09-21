"""
Doctor HITL review dashboard. Run with:
    streamlit run streamlit_doctor.py
"""
import requests
import streamlit as st

from app.config import get_settings

settings = get_settings()
API_BASE = settings.backend_base_url

st.set_page_config(page_title="Doctor Dashboard", page_icon="👩‍⚕️")
st.title("👩‍⚕️ Doctor Dashboard — HITL Queue")

doctor_id = st.text_input("Doctor ID", value="D001")


def fetch_queue() -> list[dict]:
    resp = requests.get(f"{API_BASE}/doctor/queue")
    resp.raise_for_status()
    return resp.json()


def submit_response(message_id: str, final_response: str) -> None:
    resp = requests.post(
        f"{API_BASE}/doctor/respond/{message_id}",
        json={"doctor_id": doctor_id, "final_response": final_response},
    )
    resp.raise_for_status()


if st.button("🔄 Refresh queue"):
    st.rerun()

try:
    queue = fetch_queue()
except requests.RequestException as e:
    queue = []
    st.error(f"Could not load queue: {e}")

if not queue:
    st.info("No messages waiting for review.")

for m in queue:
    with st.container(border=True):
        st.markdown(f"**Patient:** {m['patient_id']} &nbsp;|&nbsp; **Intent:** {m.get('intent')} "
                    f"&nbsp;|&nbsp; **Risk:** {m.get('risk')} ({m.get('risk_confidence', 0):.2f})")
        st.markdown(f"**Patient message:** {m['text']}")

        validation = m.get("validation") or {}
        if not validation.get("grounded", True):
            st.warning(f"⚠️ Draft may be ungrounded. Unsupported claims: "
                       f"{', '.join(validation.get('unsupported_claims', [])) or 'unspecified'}")

        with st.expander("AI's internal reasoning (not shown to patient)"):
            st.write(m.get("clinical_reasoning") or "(none)")
            if m.get("source_citations"):
                st.caption("Sources: " + ", ".join(m["source_citations"]))

        edited_text = st.text_area(
            "Response to send",
            value=m.get("draft_response") or "",
            key=f"resp_{m['message_id']}",
            height=120,
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve & Send", key=f"approve_{m['message_id']}"):
                submit_response(m["message_id"], edited_text)
                st.success("Sent.")
                st.rerun()
        with col2:
            st.caption("Editing the text above before sending counts as an edit, not a plain approval.")
