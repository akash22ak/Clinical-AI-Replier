"""
What both screens share: calling the API, and signing in.

The session token stays on the Streamlit server, in the memory of this browser
tab. It is never sent to the browser, so reloading the page means signing in again.
"""
from datetime import date, datetime

import requests
import streamlit as st

from app.config import get_settings

settings = get_settings()


class SignedOut(requests.RequestException):
    """The session ended: too old, a new password, or switched off by an admin."""


def fetch(method: str, path: str, **kwargs) -> requests.Response:
    headers = {"Authorization": f"Bearer {st.session_state.get('token', '')}"}
    r = requests.request(method, f"{settings.backend_base_url}{path}", headers=headers, **{"timeout": 10, **kwargs})
    if r.status_code == 401 and path != "/auth/login":
        st.session_state.pop("token", None)
        raise SignedOut(response=r)
    r.raise_for_status()
    return r


def call(method: str, path: str, **kwargs):
    return fetch(method, path, **kwargs).json()


def explain(e: requests.RequestException) -> str:
    if isinstance(e, SignedOut):
        return "You were signed out. Please sign in again."
    if e.response is None:
        return "The clinic can't be reached right now. Please try again."
    try:
        detail = e.response.json()["detail"]
    except (ValueError, KeyError):
        return f"Server error ({e.response.status_code}). Please try again."
    if isinstance(detail, list):  # validation errors come as a list
        detail = "; ".join(d["msg"].removeprefix("Value error, ") for d in detail)
    return str(detail)


def show_failure(e: requests.RequestException, before: str = "") -> None:
    """Not for button callbacks: after a sign-out this starts the page again, at the login."""
    if isinstance(e, SignedOut):
        st.rerun()
    st.error(f"{before} {explain(e)}".strip())


def local(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(settings.tz)


def _begin(session: dict) -> None:
    user = session["user"]
    if st.session_state.get("last_user") != user["username"]:
        st.session_state.clear()  # nothing of the previous person may stay on the screen
    st.session_state.update(
        token=session["token"], user=user, clinic_name=session["clinic_name"], last_user=user["username"])
    st.rerun()


def sign_out() -> None:
    try:
        call("POST", "/auth/logout")
    except requests.RequestException:
        pass  # the session ends by itself later
    st.session_state.clear()


def _login_form(roles: tuple[str, ...], elsewhere: str) -> None:
    with st.form("login"):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        if not st.form_submit_button("Sign in", type="primary"):
            return
    try:
        session = call("POST", "/auth/login", json={"username": username, "password": password})
        if session["user"]["role"] not in roles:
            requests.request("POST", f"{settings.backend_base_url}/auth/logout", timeout=10,
                             headers={"Authorization": f"Bearer {session['token']}"})
            st.error(elsewhere)
            return
    except requests.RequestException as e:
        st.error(explain(e))
        return
    _begin(session)


def _register_form() -> None:
    try:
        clinics = {c["clinic_id"]: c["name"] for c in call("GET", "/auth/clinics")}
    except requests.RequestException as e:
        st.error(explain(e))
        return
    if not clinics:
        st.info("Please ask the clinic for a login.")
        return
    st.caption("Already a patient here? Ask the clinic for a login, so you can see your earlier messages.")
    with st.form("register"):
        clinic_id = st.selectbox("Clinic", list(clinics), format_func=clinics.get)
        name = st.text_input("Full name", max_chars=80)
        dob = st.date_input("Date of birth", value=None, min_value=date(1900, 1, 1), max_value=date.today())
        username = st.text_input("Choose a username", max_chars=40, help="Letters, digits, dots, hyphens")
        password = st.text_input("Choose a password", type="password", help="At least 8 characters")
        again = st.text_input("The same password again", type="password")
        if not st.form_submit_button("Create account", type="primary"):
            return
    if not (name.strip() and dob and username.strip() and password):
        st.error("Please fill in everything.")
        return
    if password != again:
        st.error("The two passwords are different.")
        return
    try:
        session = call("POST", "/auth/register", json={
            "clinic_id": clinic_id, "name": name, "dob": str(dob), "username": username, "password": password})
    except requests.RequestException as e:
        st.error(explain(e))
        return
    _begin(session)


def password_form() -> None:
    with st.form("password", border=False, clear_on_submit=True):
        old = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password", help="At least 8 characters")
        again = st.text_input("New password again", type="password")
        if not st.form_submit_button("Change password"):
            return
    if new != again:
        st.error("The two new passwords are different.")
        return
    try:
        st.session_state["user"] = call(
            "POST", "/auth/password", json={"old_password": old, "new_password": new})
    except requests.RequestException as e:
        show_failure(e)
        return
    st.session_state["password_changed"] = True
    st.rerun()


def require_login(title: str, roles: tuple[str, ...], elsewhere: str, register: bool = False) -> dict:
    """The signed-in user, with the heading and the sign-out button. Otherwise shows the login and stops."""
    signed_in = "token" in st.session_state
    heading, account = st.columns([4, 1], vertical_alignment="center")
    heading.title(title)
    # Edge adds its own "show password" eye next to Streamlit's.
    st.markdown("<style>input::-ms-reveal {display: none}</style>", unsafe_allow_html=True)
    if not signed_in:
        _, middle, _ = st.columns([1, 2, 1])
        with middle:
            if register:
                login, new = st.tabs(["Sign in", "New patient"])
                with login:
                    _login_form(roles, elsewhere)
                with new:
                    _register_form()
            else:
                _login_form(roles, elsewhere)
        st.stop()
    user = st.session_state["user"]
    with account.popover(f"👤 {user['name']}", use_container_width=True):
        st.caption(f"{st.session_state['clinic_name']} · username {user['username']}")
        st.button("Sign out", on_click=sign_out, use_container_width=True)
        if not user["must_change_password"]:
            st.markdown("**Change password**")
            password_form()
    if user["must_change_password"]:
        _, middle, _ = st.columns([1, 2, 1])
        with middle:
            st.info("Welcome! Please choose your own password first.")
            password_form()
        st.stop()
    if st.session_state.pop("password_changed", False):
        st.success("Password changed. Other devices were signed out.")
    return user
