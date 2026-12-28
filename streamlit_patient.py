"""
Patient chat UI:
    streamlit run streamlit_patient.py --server.maxUploadSize 10

Left: the patient's details and documents. Right: the chat, oldest message on
top and the message box below it, like any messaging app.
"""
import base64

import requests
import streamlit as st

from app.data import MAX_FILE_MB, MAX_FILES
from app.ui import call, explain, fetch, local, require_login, show_failure

FILE_TYPES = ["jpg", "jpeg", "png", "webp", "pdf", "doc", "docx"]

st.set_page_config(page_title="Clinic Patient Portal", page_icon="🏥", layout="wide")
st.markdown("""<style>
/* st.text shows messages exactly as typed (no Markdown), but doesn't wrap by itself. */
[data-testid="stText"] * {white-space: pre-wrap; overflow-wrap: anywhere; font-family: inherit}
/* Speech bubbles, as wide as their text: the clinic on the left, the patient on the right. */
[data-testid="stChatMessage"] {width: fit-content; min-width: 7rem; max-width: 80%; padding: .6rem .9rem;
    border-radius: 1rem; border-bottom-left-radius: .2rem; background: rgba(128, 128, 128, .16)}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {margin-left: auto;
    border-radius: 1rem; border-bottom-right-radius: .2rem; background: rgba(33, 150, 83, .28)}
[data-testid="stChatMessage"] :is([data-testid="stVerticalBlock"], [data-testid="stElementContainer"],
    [data-testid="element-container"], [data-testid="stMarkdown"], [data-testid="stText"], .stButton,
    .stDownloadButton) {width: auto !important}
[data-testid="stChatMessage"] [data-testid="stVerticalBlock"] {gap: .4rem}
[data-testid^="stChatMessageAvatar"] {display: none}
/* Room for the whole chat on a laptop screen. */
[data-testid="stAppViewBlockContainer"] {padding-top: 2.5rem; padding-bottom: 1rem}
.day {text-align: center; font-size: .8rem; opacity: .6}
</style>""", unsafe_allow_html=True)


user = require_login("🏥 Clinic Patient Portal", ("PATIENT",), "This is the page for patients. "
                     "Doctors and clinic staff sign in on the staff page.", register=True)


# --- Files -------------------------------------------------------------------

@st.cache_data(max_entries=40, show_spinner=False)  # files never change, and the chat reloads every 5 seconds
def file_content(username: str, file_id: str) -> bytes:
    """The username is part of the key: this cache is shared by everyone who uses the page."""
    return fetch("GET", f"/files/{file_id}", timeout=30).content


def show_file(f: dict, place: str) -> None:
    try:
        data = file_content(user["username"], f["file_id"])
    except requests.RequestException:
        st.caption(f"📎 {f['name']} (could not be loaded)")
        return
    if f["content_type"].startswith("image/"):
        try:
            st.image(data, width=220)
        except Exception:  # a damaged picture must not break the page
            st.caption("This picture can't be shown.")
    st.download_button(f"📎 {f['name']}", data, file_name=f["name"], mime=f["content_type"],
                       key=f"{place}_{f['file_id']}")


# --- Left: details and documents ---------------------------------------------

def details() -> None:
    st.markdown(f"**{user['name']}** · Patient ID {user['person_id']}")
    # Suggested first when an appointment request doesn't say who to see.
    doctors, departments = call("GET", "/doctors"), call("GET", "/departments")
    saved = call("GET", "/preference")
    choices = {(None, None): "No preference"}
    choices |= {(None, d["department_id"]): f"Any {d['name']} doctor" for d in departments}
    choices |= {(d["doctor_id"], None): f"{d['name']} ({d['department_name']})" for d in doctors}
    keys = list(choices)
    current = (saved["doctor_id"], saved["department_id"])
    picked = st.selectbox(
        "Preferred doctor or department", keys, format_func=choices.get,
        index=keys.index(current) if current in keys else 0)
    if st.button("Save preference"):
        call("PUT", "/preference", json={"doctor_id": picked[0], "department_id": picked[1]})
        st.success("Saved.")
    with st.expander("Our doctors"):
        if doctors:
            st.caption(f"All doctors: {doctors[0]['hours']}")
        for d in doctors:
            st.caption(f"**{d['name']}**, {d['department_name']}: {d['profile']}")


def documents() -> None:
    files = call("GET", "/files")
    if not files:
        st.info("Files you attach in the chat are listed here.")
    for f in files:
        with st.container(border=True):
            show_file(f, "document")
            st.caption(f"Sent {local(f['at']):%d %b %Y, %H:%M} · {max(f['size'] // 1024, 1)} KB")


left, right = st.columns(2, gap="large")
with left:
    details_tab, documents_tab = st.tabs(["👤 My details", "📎 My documents"])
    for tab, content in ((details_tab, details), (documents_tab, documents)):
        with tab:
            try:
                content()
            except requests.RequestException as e:
                show_failure(e)


# --- Right: the chat ---------------------------------------------------------

def file_box() -> str:
    """The key of the upload box. A new key after sending is the only way to empty it."""
    return f"files_{st.session_state.get('sent', 0)}"


def jump_to_end() -> None:
    """Streamlit leaves the chat where the patient scrolled to. After their own message, show the end."""
    st.session_state["said"] = st.session_state.get("said", 0) + 1


def send(text: str, files: list = ()) -> None:
    st.session_state.pop("error", None)
    try:
        for f in files:
            if f.size > MAX_FILE_MB * 1024 * 1024:
                st.session_state["error"] = (f"Not sent. {f.name} is larger than {MAX_FILE_MB} MB.", text)
                return
        call("POST", "/messages", timeout=60, json={
            "text": text,
            "files": [{"name": f.name, "data": base64.b64encode(f.getvalue()).decode()} for f in files]})
        jump_to_end()
        if files:
            # Only then: a button in the chat reruns just the chat, so a new key would
            # reach the upload box late and lose the file the patient picks next.
            st.session_state["sent"] = st.session_state.get("sent", 0) + 1
    except requests.RequestException as e:
        st.session_state["error"] = (f"Not sent. {explain(e)}", text)


def send_typed() -> None:
    send((st.session_state["typed"] or "").strip(), st.session_state.get(file_box()) or [])


def send_files() -> None:
    send("", st.session_state.get(file_box()) or [])


def answer_offer(message_id: str, accept: bool, option: int = 0) -> None:
    st.session_state.pop("error", None)
    try:
        call("POST", f"/messages/{message_id}/proposal",
             json={"accept": accept, "option": option})
        jump_to_end()
    except requests.RequestException as e:
        if e.response is None or e.response.status_code != 409:  # 409: already answered; the chat shows how
            st.session_state["error"] = (f"Your answer was not sent. {explain(e)}", "")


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
    found = [((local(m["created_at"]), 0), "message", m, m["text"])]
    if m.get("final_response"):
        # Never above its question, whatever an upgraded message says.
        answered = max(local(m["answered_at"]), found[0][0][0])
        found.append(((answered, 1), "reply", m, m["final_response"]))
    return found + [((local(f["at"]), i), f["sender"], m, f["text"]) for i, f in enumerate(m["follow_ups"], 2)]


def show_message(m: dict) -> str:
    """The patient's own message. Returns what is happening with it."""
    if m["text"]:
        st.text(m["text"])
    for f in m["attachments"]:
        show_file(f, "chat")
    return {"PENDING": " · ⏳ Processing...",
            "HITL_PENDING": f" · 👩‍⚕️ With {m.get('assigned_doctor_name') or 'a doctor'} for review",
            }.get(m["status"], "")


def show_reply(m: dict, late: bool, latest: bool) -> None:
    st.caption(f"**{m.get('assigned_doctor_name') or 'Doctor'}**" if m["status"] == "HITL_RESOLVED" else "**Clinic**")
    if late:  # the chat had moved on before the answer came
        asked = m["text"] or m["attachments"][0]["name"]
        st.caption("In reply to:")
        st.text("“" + (asked if len(asked) <= 100 else asked[:100] + "...") + "”")
    if m.get("patient_notice"):
        st.error(m["patient_notice"], icon="🚨")
    st.write(m["final_response"])
    if m.get("proposal"):
        show_offer(m["message_id"], m["proposal"])
    if latest:  # an older question has been answered or dropped
        for i, choice in enumerate(m["choices"]):  # sent as the patient's own message, word for word
            st.button(choice, key=f"choice_{m['message_id']}_{i}", on_click=send, args=(choice,))


def show_error() -> None:
    """Called by the chat, because a button in the chat reruns only that part of the page."""
    if error := st.session_state.get("error"):
        st.error(error[0])
        if error[1]:
            st.text(error[1])  # the message box is already empty: don't lose the text


# Only the conversation refreshes, so typing a new message is never interrupted.
@st.fragment(run_every="5s")
def conversation() -> None:
    try:
        messages = call("GET", "/messages")
    except requests.RequestException as e:
        show_failure(e)
        show_error()
        return
    for m in messages:
        if m.get("patient_notice") and not m.get("final_response"):
            st.error(m["patient_notice"], icon="🚨")  # always in sight until a doctor has answered
    chat = sorted((e for m in messages for e in entries(m)), key=lambda e: e[0])
    # A box at another position is a new one for Streamlit, and a new one starts at the end.
    if st.session_state.get("said", 0) % 2:
        st.empty()
    # Streamlit keeps this box scrolled to the end, but only if the messages are directly inside it.
    with st.container(height=480, border=True):
        if not chat:
            st.caption("Write to the clinic below. For example: I'd like to see Dr. Rao tomorrow at 2 PM")
        for position, (at, kind, m, text) in enumerate(chat):
            before = chat[position - 1] if position else None
            if before is None or before[0][0].date() != at[0].date():
                st.markdown(f"<div class='day'>{at[0]:%A, %d %B %Y}</div>", unsafe_allow_html=True)
            with st.chat_message("user" if kind in ("message", "PATIENT") else "assistant"):
                state = ""
                if kind == "message":
                    state = show_message(m)
                elif kind == "reply":
                    show_reply(m, late=before[2] is not m, latest=m is messages[0])
                else:
                    st.text(text)
                st.caption(f"{at[0]:%H:%M}{state}")
    show_error()


with right:
    st.subheader("Conversation")
    conversation()
    attach, write = st.columns([1, 7], vertical_alignment="bottom")
    with attach.popover("📎", help="Attach a picture, PDF or Word document", use_container_width=True):
        attached = st.file_uploader(
            f"Pictures, PDF or Word, up to {MAX_FILES} files of {MAX_FILE_MB} MB", type=FILE_TYPES,
            accept_multiple_files=True, key=file_box())
    write.chat_input("Message the clinic", key="typed", max_chars=2000, on_submit=send_typed)
    if attached:
        names, only = st.columns([3, 2], vertical_alignment="center")
        names.text("📎 " + ", ".join(f.name for f in attached))
        only.button("Send without a message", on_click=send_files, use_container_width=True)
    st.caption("Files are read by a doctor, not by the AI.")
