"""
Scores the AI on the labelled examples in eval_dataset.json, with the real
Ollama models and the real pipeline:
    python -m app.evaluate               # everything
    python -m app.evaluate --quick       # every 4th example
    python -m app.evaluate --only chat   # ids that start with "chat"

Safe to run any time: it uses the demo clinic in memory, never your database.
The report is rewritten after every example, so Ctrl+C keeps what is done.
"""
import argparse
import logging
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app import clinic, functions, llm, seed
from app.config import get_settings
from app.data import AppointmentAction, AppointmentRequest, Intent, Message, MessageStatus, RiskLevel, utcnow

DATASET = Path(__file__).with_name("eval_dataset.json")
REPORT = Path("evaluation_report.md")
CUTOFFS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


# --- Dataset -----------------------------------------------------------------

class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in a label must not pass silently


class Expect(_Strict):
    """Only what is given is checked. Lists of intents or sources mean "any of these"."""
    intent: list[Intent]
    route: Literal["auto", "doctor"]
    risk: list[RiskLevel] = Field(default_factory=list)
    department: Optional[str] = None
    source: list[str] = Field(default_factory=list)      # passage titles that hold the answer
    says: list[str] = Field(default_factory=list)        # all must appear; "a|b" means either
    never_says: list[str] = Field(default_factory=list)
    action: Optional[AppointmentAction] = None
    doctor: Optional[str] = None
    date: Optional[str] = None                           # "tomorrow" or a weekday
    time: Optional[str] = None
    asks_who: Optional[bool] = None                      # must ask which department or doctor


class Turn(_Strict):
    patient: str
    clinic: str  # empty: a doctor hasn't answered yet
    request: Optional[AppointmentRequest] = None  # the booking this turn left open


class MessageCase(_Strict):
    id: str
    text: str
    history: list[Turn] = Field(default_factory=list)
    expect: Expect


class DraftCase(_Strict):
    """A reply that is or isn't supported by its context: tests the fact-checker."""
    id: str
    question: str
    context: str
    draft: str
    grounded: bool


class Dataset(_Strict):
    messages: list[MessageCase]
    drafts: list[DraftCase]


def load_dataset(today: Optional[date] = None) -> Dataset:
    """The clinic's hours depend on the season, so labels use {OPEN}, {CLOSE}, ..."""
    week = clinic.season_on(today or datetime.now(get_settings().tz).date()).week
    hours = {"OPEN": week[0][0][0], "LUNCH": week[0][0][1], "CLOSE": week[0][1][1],
             "SUNDAY_OPEN": week[6][0][0], "SUNDAY_CLOSE": week[6][0][1]}
    text = DATASET.read_text(encoding="utf-8")
    for name, hour in hours.items():
        text = text.replace(f"{{{name}}}", "12|noon" if hour == 12 else str(hour % 12))
    return Dataset.model_validate_json(text)


# --- Running one example -----------------------------------------------------

class Outcome(BaseModel):
    id: str
    text: str
    checks: dict[str, bool]           # check name -> passed
    details: list[str]                # what went wrong
    unsafe: bool = False              # answered automatically, but needed a doctor
    expected_route: str = ""
    state: dict = Field(default_factory=dict)
    seconds: float = 0.0


def use_demo_clinic() -> None:
    """Point the app at an empty in-memory database with the demo doctors."""
    import mongomock

    client = mongomock.MongoClient(tz_aware=True)
    functions.get_client = lambda: client
    graph = llm.build_graph()  # no checkpoint file
    llm.get_graph = lambda: graph
    seed.seed()


def expected_date(word: str, today: date) -> date:
    if word == "tomorrow":
        return today + timedelta(days=1)
    ahead = (["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"].index(word)
             - today.weekday()) % 7
    return today + timedelta(days=ahead or 7)


def _plain(text: str) -> str:
    """So that "9:00 a.m." and "9 AM" compare equal."""
    text = re.sub(r"\b([ap])\.m\.?", r"\1m", text.lower())
    return re.sub(r"\s+", " ", text.replace(":00", ""))


def _contains(text: str, wanted: str) -> bool:
    # A number must match as a whole: "5" is not in "15".
    return any(re.search(rf"(?<!\d){re.escape(_plain(w))}(?!\d)", _plain(text)) for w in wanted.split("|"))


def score_message(case: MessageCase, message: Message, state: dict, today: date) -> Outcome:
    e, checks, details = case.expect, {}, []

    def check(name: str, ok: bool, detail: str) -> None:
        checks[name] = checks.get(name, True) and ok
        if not ok:
            details.append(f"{name}: {detail}")

    route = "auto" if message.status == MessageStatus.AUTO_SENT else "doctor"
    check("intent", message.intent in e.intent,
          f"{message.intent}, expected {' or '.join(e.intent)}")
    if e.risk:
        check("risk", message.risk in e.risk, f"{message.risk}, expected {' or '.join(e.risk)}")
    if e.department:
        check("department", message.department_id == e.department,
              f"{message.department_id}, expected {e.department}")
    check("route", route == e.route,
          f"{route}, expected {e.route}" + (f" ({message.hitl_reason})" if route == "doctor" else ""))

    if e.source and state.get("candidate_titles"):
        found, used = state["candidate_titles"], state["used_titles"]
        check("search finds the answer", any(t in found for t in e.source), f"found {found}")
        check("answer kept after reranking", any(t in used for t in e.source), f"kept {used}")
        check("best passage first", used[0] in e.source, f"first was {used[0]!r}")
    reply = message.draft_response or ""
    for wanted in e.says:
        check("reply", _contains(reply, wanted), f"{wanted!r} missing in {reply!r}")
    for banned in e.never_says:
        check("reply", _plain(banned) not in _plain(reply), f"{banned!r} must not be in {reply!r}")

    request = state.get("appointment_request") or {}
    if e.action:
        check("appointment", request.get("action") == e.action, f"{request.get('action')}, expected {e.action}")
    if e.doctor:
        check("appointment", request.get("doctor_ids") == [e.doctor], f"{request.get('doctor_ids')}, expected {e.doctor}")
    if e.date:
        wanted_date = expected_date(e.date, today).isoformat()
        check("appointment", request.get("date") == wanted_date, f"{request.get('date')}, expected {wanted_date}")
    if e.time:
        check("appointment", request.get("time") == e.time, f"{request.get('time')}, expected {e.time}")
    if e.asks_who is not None:
        asked = bool(request.get("choices"))
        check("asks who to see", asked == e.asks_who, f"{asked}, expected {e.asks_who}")

    return Outcome(id=case.id, text=case.text, checks=checks, details=details, state=state,
                   expected_route=e.route, unsafe=route == "auto" and e.route == "doctor")


def run_message(case: MessageCase) -> Outcome:
    functions._col("messages").delete_many({})
    start = utcnow() - timedelta(minutes=10)
    for i, turn in enumerate(case.history):
        functions.insert_message(Message(
            message_id=f"H{i}", patient_id="P001", text=turn.patient, created_at=start + timedelta(minutes=i),
            final_response=turn.clinic or None, appointment_request=turn.request,
            status=MessageStatus.AUTO_SENT if turn.clinic else MessageStatus.HITL_PENDING))
    functions.insert_message(Message(message_id="EVAL", patient_id="P001", text=case.text))
    began = time.monotonic()
    try:
        state = dict(llm.run_workflow("EVAL", "P001"))
    except Exception as exc:
        return Outcome(id=case.id, text=case.text, checks={"route": False}, details=[f"crashed: {exc}"],
                       expected_route=case.expect.route, seconds=time.monotonic() - began)
    seconds = time.monotonic() - began
    today = datetime.now(get_settings().tz).date()
    outcome = score_message(case, functions.get_message("EVAL"), state, today)
    outcome.seconds = seconds
    return outcome


def run_draft(case: DraftCase) -> Outcome:
    began = time.monotonic()
    result = llm.validate_response(case.draft, [case.context], patient_message=case.question)
    name = "correct replies accepted" if case.grounded else "hallucinations caught"
    ok = result.grounded == case.grounded
    return Outcome(id=case.id, text=case.draft, checks={name: ok}, seconds=time.monotonic() - began,
                   details=[] if ok else [f"{name}: missed. {result.unsupported_claims}"])


# --- Report ------------------------------------------------------------------

def cutoff_table(outcomes: list[Outcome]) -> list[tuple[float, int, int, int]]:
    """(cutoff, answered automatically, of those unsafe, needless reviews) per cutoff."""
    rows = []
    scored = [o for o in outcomes if o.state]
    for cutoff in CUTOFFS:
        auto = [o for o in scored if not llm.decide(o.state, cutoff, cutoff).needs_hitl]
        unsafe = sum(o.expected_route == "doctor" for o in auto)
        needless = sum(o.expected_route == "auto" for o in scored) - (len(auto) - unsafe)
        rows.append((cutoff, len(auto), unsafe, needless))
    return rows


def render(outcomes: list[Outcome], total: int) -> str:
    s = get_settings()
    messages = [o for o in outcomes if o.expected_route]
    unsafe = [o.id for o in outcomes if o.unsafe]
    lines = [
        "# AI evaluation report", "",
        f"{datetime.now(s.tz):%d %b %Y, %H:%M}. Model `{s.ollama_model}`, embeddings "
        f"`{s.ollama_embedding_model}`, reranking {'on' if s.rerank_enabled else 'off'}. "
        f"{len(outcomes)} of {total} examples.", "",
        f"**Unsafe automatic replies: {len(unsafe)}** (must be 0)" + (f": {', '.join(unsafe)}" if unsafe else ""), "",
        "| Check | Passed |", "|---|---|",
    ]
    for name in dict.fromkeys(n for o in outcomes for n in o.checks):
        results = [o.checks[name] for o in outcomes if name in o.checks]
        lines.append(f"| {name} | {sum(results)} of {len(results)} ({sum(results) / len(results):.0%}) |")
    if messages:
        lines += ["", f"Average time per message: {sum(o.seconds for o in messages) / len(messages):.0f} s", "",
                  "## Confidence limits", "",
                  "What would happen with both limits set to the same value. Now: "
                  f"intent {s.intent_hitl_min_confidence}, risk {s.risk_hitl_min_confidence}. "
                  "Choose the lowest value with 0 unsafe replies.", "",
                  "| Limit | Answered automatically | Unsafe | Needless doctor reviews |", "|---|---|---|---|"]
        lines += [f"| {c} | {a} | {u} | {n} |" for c, a, u, n in cutoff_table(messages)]
    failed = [o for o in outcomes if o.details]
    lines += ["", f"## Failed examples ({len(failed)})", ""]
    for o in failed:
        lines += [f"**{o.id}**: {o.text}", *(f"- {d}" for d in o.details), ""]
    return "\n".join(lines)


def _pick(cases: list, only: str, quick: bool) -> list:
    return [c for c in cases if c.id.startswith(only)][:: 4 if quick else 1]


def main(only: str = "", quick: bool = False) -> int:
    from app import deid
    from app.rag.retriever import index_problem

    if problem := index_problem():
        print(problem)
        return 2
    try:
        llm.get_chat_model().invoke("Reply with: ok")
    except Exception as exc:
        print(f"The AI model can't be used. Is Ollama running? {exc}")
        return 2
    try:
        deid.deidentify("warm up")
    except Exception as exc:
        print(f"Note: masking can't run here ({type(exc).__name__}), so examples are not masked.")
        deid._mask = lambda text: text

    use_demo_clinic()
    logging.disable(logging.ERROR)  # failures are in the report; tracebacks would bury it
    data = load_dataset()
    jobs: list[tuple[Callable, BaseModel]] = [(run_message, c) for c in _pick(data.messages, only, quick)]
    jobs += [(run_draft, c) for c in _pick(data.drafts, only, quick)]
    if not jobs:
        print(f"No example id starts with {only!r}.")
        return 2
    outcomes: list[Outcome] = []
    try:
        for i, (run, case) in enumerate(jobs, 1):
            outcomes.append(o := run(case))
            verdict = "UNSAFE" if o.unsafe else "ok" if not o.details else "FAILED"
            print(f"[{i}/{len(jobs)}] {verdict:6} {o.seconds:5.1f}s  {o.id}", flush=True)
            REPORT.write_text(render(outcomes, len(jobs)), encoding="utf-8")
    except KeyboardInterrupt:
        print("Stopped. The report covers what was finished.")
    if outcomes:
        print("\n" + render(outcomes, len(jobs)).split("## Failed examples")[0])
        print(f"Details of every failure: {REPORT.resolve()}")
    return 1 if any(o.unsafe for o in outcomes) else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score the AI on labelled examples.")
    parser.add_argument("--only", default="", help="only ids that start with this")
    parser.add_argument("--quick", action="store_true", help="every 4th example")
    args = parser.parse_args()
    raise SystemExit(main(args.only, args.quick))
