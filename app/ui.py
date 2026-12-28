"""
What both screens share: calling the API, signing in, the bell and the profile menu.

The session token is also kept in a cookie, so that reloading the page doesn't
sign anybody out. The browser forgets it when it is closed, and the token stops
working on sign-out or after SESSION_HOURS, whatever the browser still has.
"""
import json
from datetime import date, datetime
from functools import wraps

import requests
import streamlit as st
import streamlit.components.v1 as components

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


def dialog(title: str):
    """
    st.dialog that always opens. Streamlit 1.38 ignores a window that comes soon after another one was closed
    with its X, if the browser is slow. At another position it is a new window for the browser.
    """
    def decorate(function):
        show = st.dialog(title)(function)

        @wraps(function)
        def show_as_new(*args, **kwargs) -> None:
            st.session_state["windows"] = st.session_state.get("windows", 0) + 1
            if st.session_state["windows"] % 2:
                st._event.empty()  # where Streamlit itself puts its windows
            show(*args, **kwargs)
        return show_as_new
    return decorate


def _begin(session: dict) -> None:
    user = session["user"]
    if st.session_state.get("last_user") != user["username"]:
        st.session_state.clear()  # nothing of the previous person may stay on the screen
    st.session_state.update(
        token=session["token"], user=user, clinic_name=session["clinic_name"], last_user=user["username"])
    st.rerun()


def _cookie_name(roles: tuple[str, ...]) -> str:
    """One per screen: browsers share cookies between the ports of one computer."""
    return "clinic_patient" if "PATIENT" in roles else "clinic_staff"


def _browser_cookies() -> dict[str, str]:
    """As they were when the page was loaded."""
    return dict(st.context.cookies)


def _run_in_browser(script: str) -> None:
    components.html(f"<script>{script}</script>", height=0)


def _keep_cookie(name: str, token: str) -> None:
    # Strict: no other website can make the browser send it.
    _run_in_browser(f"""const secure = parent.location.protocol === "https:" ? "; Secure" : "";
        parent.document.cookie = {json.dumps(f"{name}={token}; path=/; SameSite=Strict")} + secure;""")


def _drop_cookie(name: str, token: str) -> None:
    # Only this session's: another tab may have signed in since.
    _run_in_browser(f"""if (parent.document.cookie.split("; ").includes({json.dumps(f"{name}={token}")}))
        parent.document.cookie = {json.dumps(f"{name}=; path=/; SameSite=Strict; Max-Age=0")};""")


def _resume(roles: tuple[str, ...]) -> None:
    """After a reload: go on with the session in the cookie, if it is still valid."""
    token = _browser_cookies().get(_cookie_name(roles), "")
    if not token or token == st.session_state.get("ended"):
        return
    try:
        r = requests.get(f"{settings.backend_base_url}/auth/me", headers={"Authorization": f"Bearer {token}"}, timeout=10)
    except requests.RequestException:
        return  # tried again on the next run
    if r.ok and r.json()["user"]["role"] in roles:
        _begin(r.json())
    if r.status_code == 401:
        st.session_state["ended"] = token


def sign_out() -> None:
    token = st.session_state.get("token", "")
    try:
        call("POST", "/auth/logout")
    except requests.RequestException:
        pass  # the session ends by itself later
    st.session_state.clear()
    st.session_state["ended"] = token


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
        if not st.form_submit_button("Save password", type="primary"):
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
    st.session_state["saved"] = "Password changed. Other devices were signed out."
    st.rerun()


@dialog("Change password")
def password_dialog() -> None:
    password_form()


@dialog("Edit profile")
def profile_dialog() -> None:
    try:
        p = call("GET", "/auth/profile")
    except requests.RequestException as e:
        show_failure(e)
        return
    role, new = st.session_state["user"]["role"], {}
    with st.form("profile", border=False):
        new["name"] = st.text_input("Name", p["name"], max_chars=80)
        if role == "PATIENT":
            new["email"] = st.text_input("Email", p["email"] or "", max_chars=100)
            new["phone"] = st.text_input("Phone", p["phone"] or "", max_chars=30)
            st.text_input("Date of birth", p["dob"], disabled=True, help="Please ask the clinic to correct it.")
        elif role == "DOCTOR":
            new["about"] = st.text_area("About you (patients see this)", p["about"], max_chars=300)
            st.text_input("Department", p["department_name"], disabled=True, help="Only an admin can change it.")
        if not st.form_submit_button("Save profile", type="primary"):
            return
    try:
        st.session_state["user"] = call("PUT", "/auth/profile", json=new)
    except requests.RequestException as e:
        show_failure(e)
        return
    st.session_state["saved"] = "Profile saved."
    st.rerun()


# --- The bell and the profile menu -------------------------------------------

# Two round icons at the right end of the top line; the number sits on the corner of the bell.
_STYLE = """<style>
input::-ms-reveal {display: none}  /* Edge adds its own "show password" eye next to Streamlit's */
/* The scripts are invisible, but would still push down what is next to them. */
.element-container:has(iframe[height="0"]) {position: absolute}
[data-testid="stPopoverBody"] .element-container:has(iframe[height="0"]) + .element-container {display: none}
[data-testid="stHorizontalBlock"]:has(.top-line) {flex-wrap: nowrap}
[data-testid="stHorizontalBlock"]:has(.top-line) > div {min-width: 0}
[data-testid="stHorizontalBlock"]:has(.top-line) > div:not(:first-child) {flex: 0 0 2.5rem}
[data-testid="stHorizontalBlock"]:has(.top-line) [data-testid="stPopover"] button {position: relative; width: 2.5rem;
    height: 2.5rem; min-height: 0; padding: 0; border: none; border-radius: 50%; justify-content: center}
[data-testid="stHorizontalBlock"]:has(.top-line) [data-testid="stPopover"] button svg {display: none}
[data-testid="stHorizontalBlock"]:has(.top-line) [data-testid="stPopover"] button p {font-size: 1.6rem; line-height: 1}
[data-testid="stHorizontalBlock"]:has(.top-line) [data-testid="stPopover"] button strong {position: absolute; top: 0;
    right: 0; min-width: 1.05rem; padding: 0 .25rem; border-radius: 1rem; background: #d32f2f; color: white;
    font-size: .7rem; line-height: 1.05rem}
</style>"""


def _drop_down(icon: str):
    # One position further, it is a new one for Streamlit, and a new one is closed.
    if st.session_state.get("menus_closed", 0) % 2:
        st.empty()
    return st.popover(icon)


def _close_drop_downs() -> None:
    st.session_state["menus_closed"] = st.session_state.get("menus_closed", 0) + 1


def _tell_seen(found: list[dict]) -> None:
    # Remembered, or the "New" marks would vanish while they are being read.
    st.session_state["fresh"] = [n["at"] + n["text"] for n in found if n["unread"]]
    try:
        call("POST", "/notifications/seen", json={"until": found[0]["at"]})
    except requests.RequestException:
        pass  # they stay new


def _clear(found: list[dict]) -> None:
    try:
        call("POST", "/notifications/clear", json={"until": found[0]["at"]})
    except requests.RequestException as e:
        st.toast(explain(e))


def _show_all() -> None:
    st.session_state["show_all"] = True
    _close_drop_downs()


def _notification_rows(found: list[dict]) -> None:
    for n in found:
        new = n["unread"] or n["at"] + n["text"] in st.session_state.get("fresh", [])
        with st.container(border=True):
            st.text(n["text"])
            st.caption(f"{'🔵 **New** · ' if new else ''}{local(n['at']):%d %b, %H:%M}")


@dialog("All notifications")
def notifications_dialog() -> None:
    try:
        found = call("GET", "/notifications")
    except requests.RequestException as e:
        show_failure(e)
        return
    if not found:
        st.info("No notifications.")
    _notification_rows(found)


@st.fragment(run_every="15s")
def bell() -> None:
    try:
        found = call("GET", "/notifications")
    except SignedOut:
        st.rerun()
    except requests.RequestException:
        found = []  # the page itself says what is wrong
    new = sum(n["unread"] for n in found)
    with _drop_down(":material/notifications:" + (f"**{new}**" if new else "")):
        if found:
            # Opening it happens only in the browser. Streamlit builds the list once hidden, for the page, and again
            # when it opens. Then this script presses the button after it, which is never visible: that is how the
            # server learns that the list was looked at.
            _run_in_browser("""if (frameElement.closest("[data-testid=stPopoverBody]"))
                frameElement.closest(".element-container").nextElementSibling.querySelector("button").click();""")
            st.button("Seen", key="bell_seen", on_click=_tell_seen, args=(found,))
        st.markdown("**Notifications**")
        if not found:
            st.caption("No notifications.")
        _notification_rows(found[:4])
        left, right = st.columns(2)
        show_all = left.button("Show all", on_click=_show_all, disabled=not found, use_container_width=True)
        right.button("Clear", on_click=_clear, args=(found,), disabled=not found, use_container_width=True)
    if show_all:
        st.rerun()  # the window belongs to the whole page: this part redraws itself, which would close it


def _profile_menu(user: dict, only_leave: bool) -> str | None:
    """Returns what was chosen."""
    chosen = None
    with _drop_down(":material/account_circle:"):
        st.markdown(f"**Hi {user['name']}**")
        if not only_leave:
            for label in ("Edit profile", "Change password"):
                if st.button(label, on_click=_close_drop_downs, use_container_width=True):
                    chosen = label
        st.button("Log out", on_click=sign_out, use_container_width=True)
    return chosen


def _login_page(roles: tuple[str, ...], elsewhere: str, register: bool) -> None:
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
        if ended := st.session_state.get("ended"):
            _drop_cookie(_cookie_name(roles), ended)


def require_login(title: str, roles: tuple[str, ...], elsewhere: str, register: bool = False) -> dict:
    """The signed-in user, with the top line of the page. Otherwise shows the login and stops."""
    if "token" not in st.session_state:
        _resume(roles)
    signed_in = "token" in st.session_state
    heading, bell_place, profile = st.columns([12, 1, 1], vertical_alignment="center")
    heading.title(title)
    st.markdown(_STYLE, unsafe_allow_html=True)
    if not signed_in:
        _login_page(roles, elsewhere, register)
        st.stop()

    user = st.session_state["user"]
    heading.markdown("<i class='top-line'></i>", unsafe_allow_html=True)
    _keep_cookie(_cookie_name(roles), st.session_state["token"])
    with profile:
        chosen = _profile_menu(user, only_leave=user["must_change_password"])
    if user["must_change_password"]:
        _, middle, _ = st.columns([1, 2, 1])
        with middle:
            st.info("Welcome! Please choose your own password first.")
            password_form()
        st.stop()

    with bell_place:
        bell()
    if chosen == "Edit profile":
        profile_dialog()
    elif chosen == "Change password":
        password_dialog()
    elif st.session_state.pop("show_all", False):
        notifications_dialog()
    if saved := st.session_state.pop("saved", None):
        st.toast(saved, icon="✅")
    return user
