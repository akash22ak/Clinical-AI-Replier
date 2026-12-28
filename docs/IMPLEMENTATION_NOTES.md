# Implementation notes — exact patterns for the tricky parts

> **Implemented in Dec 2026. The code is now the reference.** Superseded here: section 1
> (Ollama replaced Groq/Gemini), `RetryPolicy`, and `run_workflow(raw_text)`, which now
> takes only ids so raw text never reaches the checkpoint file.

Patterns marked ✅ were run and verified in a sandbox (graph smoke-tested with
mocked LLMs: auto-send path, prescription→HITL path, exception→HITL path).
Patterns marked ⚠️ are sketches — test them.

---------------------------------------------------------------------------
## 1. LLM gateway (app/llm.py) ✅ (chain construction verified)
Groq is PRIMARY (via LiteLLM), Gemini is FALLBACK (native client). Every LLM
call site (intent/risk, generation, validation) goes through one function.

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_litellm import ChatLiteLLM

def get_primary_model(temperature: float = 0.0) -> ChatLiteLLM:
    s = get_settings()
    return ChatLiteLLM(model=f"groq/{s.groq_model}", api_key=s.groq_api_key,
                       temperature=temperature)

def get_fallback_model(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    s = get_settings()
    return ChatGoogleGenerativeAI(model=s.gemini_model,
                                  google_api_key=s.gemini_api_key,
                                  temperature=temperature)

def get_model_with_fallback(schema: type[BaseModel], temperature: float = 0.0):
    # bind structured output to EACH side BEFORE chaining, so either provider
    # returns the same Pydantic type
    primary = get_primary_model(temperature).with_structured_output(schema)
    fallback = get_fallback_model(temperature).with_structured_output(schema)
    return primary.with_fallbacks([fallback])
```
Known debt (do not fix now): `langchain-google-genai==2.0.4` depends on the
deprecated `google.generativeai` package and prints an end-of-support warning.
It works. Migrating needs LangChain 1.x (langchain-core ≥1.x), which conflicts
with the rest of the pinned stack — a future milestone.

## 2. Graph assembly ✅
```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.pregel import RetryPolicy

LLM_NODE_RETRY = RetryPolicy(max_attempts=3)

graph = StateGraph(GraphState)
graph.add_node("fetch_context", node_fetch_context)
graph.add_node("deidentify", node_deidentify)
graph.add_node("classify_intent_risk", node_classify, retry=LLM_NODE_RETRY)
graph.add_node("rag_retrieve", node_rag_retrieve, retry=LLM_NODE_RETRY)
graph.add_node("appointment_lookup", node_appointment_lookup, retry=LLM_NODE_RETRY)
graph.add_node("validate", node_validate, retry=LLM_NODE_RETRY)
graph.add_node("auto_finalize", node_auto_finalize)
graph.add_node("hitl_queue", node_hitl_queue)
graph.add_node("persist", node_persist)

# two entry points -> LangGraph runs them concurrently, both feed classify
graph.set_entry_point("fetch_context")
graph.set_entry_point("deidentify")
graph.add_edge("fetch_context", "classify_intent_risk")
graph.add_edge("deidentify", "classify_intent_risk")
graph.add_conditional_edges("classify_intent_risk", route_after_classify,
    {"appointment_lookup": "appointment_lookup", "rag_retrieve": "rag_retrieve"})
graph.add_edge("appointment_lookup", "validate")
graph.add_edge("rag_retrieve", "validate")
graph.add_conditional_edges("validate", route_after_validate,
    {"auto_finalize": "auto_finalize", "hitl_queue": "hitl_queue"})
graph.add_edge("auto_finalize", "persist")
graph.add_edge("hitl_queue", "persist")
graph.add_edge("persist", END)

# SqliteSaver.from_conn_string() is a CONTEXT MANAGER -- do not pass it to
# compile(). Open the connection yourself so it lives for the process:
conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False)
checkpointer = SqliteSaver(conn)
checkpointer.setup()          # creates `checkpoints` + `writes` tables
compiled = graph.compile(checkpointer=checkpointer)
```
Invoke with `config={"configurable": {"thread_id": message_id}}`.

The two nodes that call `run_rag_pipeline` import it INSIDE the function body
(circular-import avoidance; see CLAUDE.md gotcha #8).

## 3. Node/routing rules ✅ (each was a real bug)
```python
def node_validate(state):
    result = validate_response(state["draft_response"],
                               state.get("context_chunks", []),
                               appointment_info=state.get("appointment_info") or None)
    decision = needs_hitl(intent=Intent(state["intent"]),
                          risk=RiskLevel(state["risk"]),
                          risk_confidence=state["risk_confidence"],
                          grounded=result.grounded,
                          min_confidence=get_settings().risk_hitl_min_confidence)
    return {"grounded": result.grounded,
            "unsupported_claims": result.unsupported_claims,
            "needs_hitl": decision.needs_hitl,      # decided INSIDE a node
            "hitl_reason": decision.reason}

def route_after_validate(state):                    # PURE reader, no mutation
    return "hitl_queue" if state["needs_hitl"] else "auto_finalize"

def node_persist(state):
    update_message(state["message_id"], {...fields...},
                   new_status=MessageStatus(state["status"]))
    return {"persisted": True}      # NEVER return {} -> InvalidUpdateError
```
`GraphState` (TypedDict, total=False) needs `needs_hitl: bool`,
`hitl_reason: str | None`, `persisted: bool` in addition to the obvious keys.

## 4. Routing policy ✅
```python
class HitlDecision(BaseModel):
    needs_hitl: bool
    reason: str | None = None

def needs_hitl(intent, risk, risk_confidence, grounded, min_confidence) -> HitlDecision:
    if intent == Intent.PRESCRIPTION_REFILL:
        return HitlDecision(needs_hitl=True,
            reason="Prescription refills always require doctor review, regardless of risk score.")
    if risk != RiskLevel.LOW:
        return HitlDecision(needs_hitl=True, reason=f"Risk classified as {risk.value}, not LOW.")
    if risk_confidence < min_confidence:
        return HitlDecision(needs_hitl=True,
            reason=f"Risk confidence {risk_confidence:.2f} is below the {min_confidence:.2f} threshold.")
    if not grounded:
        return HitlDecision(needs_hitl=True,
            reason="The draft response wasn't fully grounded in the retrieved context.")
    return HitlDecision(needs_hitl=False)
```
Tests must cover: refill override beats LOW/0.99/grounded; each reason string;
confidence exactly at threshold is NOT below it.

## 5. Intent/risk + validation fail-safes ✅
```python
class IntentRiskResult(BaseModel):
    reasoning: str = Field(description="brief chain-of-thought BEFORE choosing enums")
    intent: Intent
    intent_confidence: float = Field(ge=0, le=1)
    risk: RiskLevel
    risk_confidence: float = Field(ge=0, le=1)

_UNKNOWN_HIGH_RISK = IntentRiskResult(reasoning="classification failed; defaulting to safe",
    intent=Intent.UNKNOWN, intent_confidence=0.0,
    risk=RiskLevel.HIGH, risk_confidence=1.0)

def classify_intent_risk(text):
    try:    return get_model_with_fallback(IntentRiskResult).invoke([...])
    except Exception: return _UNKNOWN_HIGH_RISK

def validate_response(draft, context_chunks, appointment_info=None):
    # appointment_info MUST be in the prompt, or every booked-slot time is
    # flagged as a hallucination
    try:    return get_model_with_fallback(ValidationResult).invoke([...])
    except Exception as exc:
        return ValidationResult(grounded=False,
            unsupported_claims=[f"Validation step failed ({exc.__class__.__name__}) -- defaulting to ungrounded."])
```

## 6. run_workflow ✅
```python
def run_workflow(message_id, patient_id, raw_text):
    config = {"configurable": {"thread_id": message_id}}
    try:
        return get_graph().invoke({"message_id": message_id, "patient_id": patient_id,
                                   "raw_text": raw_text}, config=config)
    except Exception as exc:
        update_message(message_id, {"clinical_reasoning": f"Automated processing failed: {exc}"},
                       new_status=MessageStatus.HITL_PENDING)
        raise            # still log it
```

## 7. functions.py ✅
```python
# two clients, same URI, tz_aware=True on both
MongoClient(uri, tz_aware=True)        # sync  -> LangGraph pipeline
AsyncMongoClient(uri, tz_aware=True)   # async -> FastAPI routes

def update_message(message_id, updates, new_status=None):
    now = datetime.now(timezone.utc)
    updates = {**updates, "updated_at": now}
    if new_status is not None:
        updates["status"] = new_status.value          # flat field (queryable)
    op = {"$set": updates}
    if new_status is not None:
        op["$push"] = {"status_history": {"status": new_status.value, "at": now}}
    messages_col().update_one({"message_id": message_id}, op)

# partial index: only HITL queue items cost RAM
messages_col().create_index("status",
    partialFilterExpression={"status": MessageStatus.HITL_PENDING.value})
```
Also needed here (was `app/db/ids.py`): `new_message_id()` →
`f"M{uuid.uuid4().hex[:10].upper()}"`.

N+1 fix for `find_first_available_slot`: ONE call to
`get_appointments_for_doctor_range(doctor_id, window_start, window_end)`, bucket
booked starts by day in a dict, then iterate days in memory. Slot rules:
Mon–Sat 09–17 1-hour slots minus 12:00–13:00; Sunday 09:00–11:00 only.

Async helpers needed by api.py: `aget_patient`, `ainsert_message`,
`aget_message`, `aget_messages_for_patient`, `aget_hitl_queue`,
`aupdate_message`. Async cursors: `await cursor.to_list(length=...)`.

## 8. api.py ⚠️ (sketch)
> Milestone 5: messages wait in MongoDB for `app/worker.py` (no BackgroundTasks), and every route gets the
> patient, doctor and clinic from the login. See CLAUDE.md.

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_indexes()                       # sync one-off at startup is fine
    yield
    await get_async_client().close()

app = FastAPI(title="Clinic AI Replier", lifespan=lifespan)

@app.post("/messages", response_model=MessagePatientView)
async def post_message(payload: MessageIn, background_tasks: BackgroundTasks):
    if await aget_patient(payload.patient_id) is None:
        raise HTTPException(404, ...)
    msg = Message(message_id=new_message_id(), patient_id=payload.patient_id, text=payload.text)
    await ainsert_message(msg)
    background_tasks.add_task(run_workflow, msg.message_id, msg.patient_id, msg.text)  # SYNC fn
    return msg

@app.get("/messages/{patient_id}", response_model=list[MessagePatientView])
@app.get("/doctor/queue")                       # internal view is fine here
@app.post("/doctor/respond/{message_id}")
@app.get("/health")
```
Make the 409 **atomic**, not check-then-update (two doctors can both pass a
read check): do the update with the status in the filter —
`update_one({"message_id": id, "status": "HITL_PENDING"}, ...)` — and return 409
when `matched_count == 0`. Set `edited = final_response.strip() != draft.strip()`.
`resolved_by = doctor_id`; use `new_status=HITL_RESOLVED` so history records it.

## 9. Streamlit ⚠️ (sketches)
Patient — poll without blocking input:
```python
@st.fragment(run_every="5s")
def history(patient_id: str): ...   # fetch + render only this section
```
Keep the message form OUTSIDE the fragment. (Optionally only poll while a
message is PENDING/HITL_PENDING.)

Doctor — single-item triage + safe submit:
```python
queue = fetch_queue()
idx = min(st.session_state.get("idx", 0), max(len(queue) - 1, 0))
item = queue[idx]                       # render ONE item: text, intent, risk,
                                        # hitl_reason, unsupported_claims, editable draft
try:
    r = requests.post(url, json=payload, timeout=10); r.raise_for_status()
except requests.HTTPError as e:
    if e.response is not None and e.response.status_code == 409:
        st.session_state["flash"] = "Already resolved by another doctor."   # survives rerun
        st.rerun()
    st.error(f"Server error ({e.response.status_code}). Try again.")
except requests.RequestException as e:
    st.error(f"Could not reach the backend: {e}")
```
Show the flash message at the top of the page after the rerun (a warning drawn
right before `st.rerun()` is wiped by the rerun).

## 10. Tests (pure logic, no network)
- `test_data.py`: defaults (`status=PENDING`, `status_history` seeded with
  PENDING, `edited=False`), invalid enum rejected, `MessagePatientView` has none
  of the internal fields.
- `test_llm.py`: `needs_hitl` matrix above; `classify_intent_risk` returns the
  UNKNOWN/HIGH fallback when the model raises; `validate_response` returns
  `grounded=False` when the model raises (monkeypatch `get_model_with_fallback`).
- `test_functions.py`: slots (lunch excluded, Sunday 2 slots); first-available
  skips booked; **a single Mongo call regardless of `search_days`** (monkeypatch
  the range fetcher and assert call count == 1); tz-aware datetimes throughout.
- Graph smoke test with mocked LLM/RAG + mongomock for the three paths in the
  header of this file.

## 11. Windows specifics
- `run.bat` must launch: mongod (optional), `uvicorn app.api:app`, and both
  Streamlit apps. Update module paths from `app.api.main:app` to `app.api:app`.
- `python -m spacy download en_core_web_lg` is a separate step; Presidio fails
  at first call (not at import) if the model is missing.

---

## Milestone 2 (current code; where older sections differ, this one wins)

- Appointment functions moved from `functions.py` to `app/clinic.py`. `free_slots` makes one
  query for all doctors and days, then checks each doctor's own hours and leave in memory.
- **Confirming an offer:** `find_one_and_update` on `proposal.status == PENDING` claims the offer
  and stores the patient's answer in the same write; then the appointment changes; then the result
  is stored. If the server stops in between, `Appointment.history.message_id` shows whether the
  change was made.
- **Masking around doctor names:** Presidio would mask "Dr. Rao" as a person. `deidentify(text, keep)`
  splits the text at the names found by `find_doctor_mentions` and masks only the pieces between them.
  An unknown doctor's name is not kept and not stored in the state, only a yes/no flag.
- **Live facts are not indexed:** doctors and hours come from `clinic_directory()` at reply time.
  The index stores a fingerprint of the documents, so `/health` reports an outdated index.
- **Doctors are stored with `model_dump(mode="json")`**, because BSON has no date-without-time type.
- **Upgrade:** `migrate_from_milestone_1()` runs at startup and in `app.seed`, and does nothing the
  second time.

## Milestone 3 (current code; where older sections differ, this one wins)

- `retrieve_clinic_context` became `search(queries)`: hybrid results per wording, merged with RRF.
- `run_rag_pipeline` returns a `RagResult` (draft, context, titles before and after reranking,
  `answered`). `answered` is false if the reranker found nothing or the draft says so.
- `needs_hitl` takes both confidences and both limits. `decide(state, min_intent, min_risk)` applies it
  to a graph state, so the evaluation can replay recorded results with other limits.
- The state also holds the masked `conversation`. Doctors named in earlier patient messages count
  only if the new message names none (`recent_doctor_ids`).
- Evaluation cases use demo doctors, so their labels don't depend on the user's database.

## Milestone 3.1 (user feedback; where older sections differ, this one wins)

- `Doctor.schedule`, `WeeklySchedule` and the schedule route are gone. `slots_for_day` uses
  `CLINIC_HOURS`. Old `schedule` fields in MongoDB are ignored.
- `propose_appointment_change` returns `AppointmentReply(text, proposal, choices)`. `choices` is set
  when it asks for a department or doctor instead of offering times.
- `_merge_request` combines the model's values with the open `AppointmentRequest`. A message that says
  "an appointment" or "my appointment" is a request of its own, unless it answers an open question.
- `is_plain_request`: if a message holds only filler, date and booking words, a department guessed by
  the model is dropped.
- Streamlit's `AppTest` reruns the whole page, not only an `st.dialog`, so check pop-ups in a browser too.

## Milestone 3.2 (user feedback; where older sections differ, this one wins)

- `CLINIC_HOURS` became `SUMMER` and `WINTER`. `season_on(day)` picks one by month.
- "Clinic Timings" is a live passage from `clinic_timings()`, like the doctor directory. It lists the
  current season first. Live passages are always kept when reranking is off or fails.
- Evaluation labels use `{OPEN}`, `{LUNCH}`, `{CLOSE}`, `{SUNDAY_OPEN}` and `{SUNDAY_CLOSE}`, filled in for the season.
- The doctor screen shows confirmations in a container that always exists. Otherwise the elements below
  shift and Streamlit jumps back to the first tab.

## Milestone 4 (current code; where older sections differ, this one wins)

- Queue logic moved from `functions.py` to `clinic.py` (`doctor_queue`, `visible_to`), because deadlines need
  the clinic hours. It is one rule in Python instead of a rule plus a matching Mongo query.
- Review actions are sync functions run with `run_in_threadpool`, like the rest of `clinic.py`.
- The text box key changes when a draft is rejected; otherwise Streamlit keeps showing the old text.
- The queue doesn't reload by itself (that would interrupt typing). `new_message_alert` is a separate fragment.
- The patient chat is built from `entries()` with (time, number) keys. A reply is timed by `answered_at`.
