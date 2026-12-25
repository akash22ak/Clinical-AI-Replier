"""
Doctor review dashboard, one message at a time, most urgent first:
    streamlit run streamlit_doctor.py --server.port 8502
"""
import requests
import streamlit as st

from app.config import get_settings

settings = get_settings()
API = settings.backend_base_url

st.set_page_config(page_title="Doctor Dashboard", page_icon="👩‍⚕️")
st.title("👩‍⚕️ Doctor Dashboard")

# Set before a rerun, shown after it: anything drawn just before is wiped.
if flash := st.session_state.pop("flash", None):
    getattr(st, flash[0])(flash[1])

doctor_id = st.text_input("Doctor ID", value=settings.doctor_id)


def move(step: int) -> None:
    st.session_state["idx"] = st.session_state.get("idx", 0) + step


def submit(message_id: str, text: str) -> None:
    try:
        r = requests.post(f"{API}/doctor/respond/{message_id}", timeout=10,
                          json={"doctor_id": doctor_id, "final_response": text})
        if r.status_code == 409:
            st.session_state["flash"] = ("warning", "That message was already resolved.")
        elif r.status_code == 403:
            st.error("Unknown doctor ID.")
            return
        else:
            r.raise_for_status()
            st.session_state["flash"] = ("success", "Sent.")
    except requests.HTTPError as e:
        st.error(f"Server error ({e.response.status_code}). Nothing was sent; please try again.")
        return
    except requests.RequestException as e:
        st.error(f"Could not reach the backend: {e}")
        return
    st.rerun()


st.button("🔄 Refresh queue")
try:
    response = requests.get(f"{API}/doctor/queue", timeout=10)
    response.raise_for_status()
    queue = response.json()
except requests.RequestException as e:
    st.error(f"Could not load the queue: {e}")
    st.stop()

if not queue:
    st.info("No messages waiting for review.")
    st.stop()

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
    st.warning(f"**Why this needs you:** {m.get('hitl_reason') or 'not recorded'}")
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
