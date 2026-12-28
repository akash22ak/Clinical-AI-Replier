# CLAUDE.md — Clinic AI Replier (Milestone 4)

A demo clinic messaging system: ONE clinic, several departments and doctors, many patients.
A patient message goes through a LangGraph pipeline (de-identify → classify →
retrieve/lookup → draft → validate) and is either auto-answered or routed to a
doctor for human-in-the-loop (HITL) review. College-level project, built to a
production-minded standard.

Read first: `docs/reference/Clinic_TDD.pdf` (original spec),
`docs/REVIEW_FEEDBACK.md` (the review checklist + status of every item),
`docs/IMPLEMENTATION_NOTES.md` (exact patterns for the tricky parts),
`docs/reference/llm_gateway_tutorial.ipynb` (gateway concept reference).

## Core principle (never violate)
The LLM decides *what the patient is saying*; deterministic backend code decides
*what the system is allowed to do*. The LLM never writes to MongoDB and never
sends anything to a patient directly. Routing/HITL decisions are pure functions.

## Hard constraints
- **Free/public tools only.** No paid services or paid API tiers. Before adding
  ANY dependency, say so and verify it resolves (see "Dependencies").
- Dev machine is **Windows** (`.venv`, uv or pip). Nothing may require MSVC /
  a from-source build. Prefer packages with prebuilt Windows wheels.
- Excluded by the TDD (do not add): Redis, RQ, Celery, Kafka, Kubernetes,
  Prometheus/Grafana, external EHR. (Multiple doctors/departments arrived with Milestone 2.)
- **Local Ollama only** (user decision, Dec 2026): `qwen3:8b` for chat, `qwen3-embedding:8b`
  for embeddings. No Groq, Gemini, LiteLLM or Hugging Face, and no cloud fallback.
- After each development step, give the user a zip of all changed files: they test on
  another machine.
- The user wants **few files**: flat modules, not deep packages. Do not create
  new files/folders unless clearly necessary.
- Never read, print, edit, or delete `.env`, `data/` (local mongod files), or
  `chroma_store/`. Use `.env.example` for reference.

## Stack (pinned in requirements.txt — do not "upgrade" casually)
Python 3.12/3.13 · FastAPI + Uvicorn · Streamlit 1.38 · LangGraph 0.2.34 +
langgraph-checkpoint-sqlite 2.0.11 · LangChain 0.3.x line · **Ollama** via
langchain-ollama 0.3.10 (`ChatOllama`, `OllamaEmbeddings`) · ChromaDB 1.x
+ BM25 hybrid (`EnsembleRetriever`, RRF) · Presidio + spaCy `en_core_web_lg` ·
MongoDB (local `mongod` or Atlas) via pymongo 4.18 (sync **and** async clients)
· pytest + mongomock.

## Target structure (flat on purpose)
```
app/
  __init__.py
  config.py          # pydantic-settings; all env vars
  data.py            # ALL schemas/enums
  functions.py       # Mongo clients (sync+async), indexes, patients, files, messages
  clinic.py          # departments, doctors, clinic hours, leave, doctor routing, review queue + actions, appointments, upgrade from M1
  seed.py            # demo data: python -m app.seed
  deid.py            # Presidio wrapper
  llm.py             # gateway + intent/risk + validation + routing policy + LangGraph graph + run_workflow
  api.py             # FastAPI app (async routes, lifespan)
  evaluate.py        # python -m app.evaluate: scores the real models on eval_dataset.json
  eval_dataset.json  # labelled messages and drafts
  rag/
    __init__.py
    retriever.py     # one passage per topic, Chroma build, BM25+dense search over several wordings
    generator.py     # structured draft-response generation
    rag_pipeline.py  # search + rerank + draft in one call
    documents/clinic_info.md
streamlit_patient.py
streamlit_doctor.py
run.bat              # Windows launcher — update for new module paths
tests/               # data, functions, clinic, llm, api + screens, deid (deid needs the spaCy model)
```
The first version's package folders (`app/llm/`, `app/api/`, ...) must not come back:
see gotcha #1.

## Commands
```
uv pip install -r requirements.txt
python -m spacy download en_core_web_lg
mongod --dbpath ./data/db                       # or point MONGODB_URI at Atlas
python -m app.seed
python -m app.rag.retriever                     # (re)build Chroma index
python -m app.evaluate --quick                  # score the AI (needs Ollama and the index)
uvicorn app.api:app --reload --port 8000
streamlit run streamlit_patient.py
streamlit run streamlit_doctor.py --server.port 8502
pytest tests/ -v
```
Health check: `GET http://localhost:8000/health`.

## Pipeline (LangGraph)
```
fetch_context ┐
              ├─> classify_intent_risk ─> route ─┬─> appointment_lookup ─┐
deidentify   ┘                                    └─> rag_retrieve ───────┤
                                                                          v
                          validate ─> route ─┬─> auto_finalize ─┐
                                             └─> hitl_queue ────┴─> persist -> END
```
- `fetch_context` ∥ `deidentify` run in parallel (independent, always both needed).
- Do **NOT** parallelize `classify` with `rag_retrieve`: the appointment path
  uses a *different* RAG query, so the result would be wasted on scheduling
  intents. (Decision made with the user.)
- `invoke_structured` retries once at a higher temperature. No node RetryPolicy: LLM
  failures are caught inside the nodes and become "a human reviews it".
- State holds masked text only (it is written to the checkpoint file). The raw text is
  read from Mongo inside `node_deidentify`.
- Appointment replies are fixed text plus an `AppointmentProposal` (1-3 options). Bookings change
  only in `clinic.answer_proposal`, after the patient confirms. Unique partial indexes block double
  booking of a doctor or a patient.
- `Message.appointment_request` keeps an open booking or move, so the next message can build on it by
  code (`_merge_request`). An answer that only says who ("Dermatology") skips the LLM (`only_says_who`).
- The button text is `AppointmentProposal.label`. The chat stores exactly that text: never reword it.
- The patient's answer and the result are stored in `Message.follow_ups` with times, and each change
  in `Appointment.history`. The offer goes PENDING -> PROCESSING -> CONFIRMED/FAILED, so a restart
  halfway can be finished truthfully (`recover_after_restart`).
- Checkpointer: durable `SqliteSaver` on `CHECKPOINT_DB_PATH`, `thread_id=message_id`.
- `run_workflow` wraps `graph.invoke`; on ANY exception a still-`PENDING` message goes to
  `HITL_PENDING` (error in `hitl_reason`) and it re-raises. Startup does the same for
  messages interrupted by a restart, so run ONE backend process.

## Better AI (Milestone 3)
- One classification call returns the labels AND `search_query` (the message as a full question,
  using the last 3 messages of the past day, masked). No separate rewriting call: each call is slow.
- Search runs on the original and the rewritten text; `rerank` lets the LLM pick passage numbers,
  which code checks. If reranking fails, the search order stands. `RERANK_ENABLED=false` skips it.
- `right_week` (code) decides which Friday is meant: the model often picked the week after.
- `unsupported_facts` and `invented_services` (code) run before the LLM fact-check and skip it if something is invented.
- Citations are filtered to titles of passages that were really used.
- `app.evaluate` runs `run_workflow` on an in-memory clinic (mongomock). **0 unsafe automatic
  replies is the bar.** Rerun it after changing a prompt, model or limit. Never copy dataset
  examples into a prompt (a test checks this).

## HITL routing policy — `needs_hitl(...) -> HitlDecision(needs_hitl, reason)`
Evaluated in this order; first match wins; `reason` is shown to the doctor:
1. intent is refill, medication question, symptom, medical advice or unknown → HITL always
2. `risk != LOW`
3. the patient attached a file (the model can't read it);
   then symptom or medicine words, if the reply is written by the LLM (not fixed appointment text);
   then the clinic's own `ReviewRules.review_intents`
4. `intent_confidence < INTENT_HITL_MIN_CONFIDENCE` (0.6) or `risk_confidence <
   RISK_HITL_MIN_CONFIDENCE` (0.7)
5. the clinic information doesn't answer the question (except small talk)
6. `grounded == False`

Emergency wording (`has_red_flag`, a regex on the original text) forces risk to HIGH and
shows the patient a fixed notice immediately, even if the LLM is down.

## Doctor routing (`clinic.py`, deterministic)
- Doctor names are found by code in the original text (`find_doctor_mentions`) and kept through
  masking as "Dr. Kavya Rao (D003)". The LLM can only pick among doctors the patient named.
- **Booking needs a named doctor or department** (user decision, Dec 2026). Otherwise `_ask_who` asks,
  with `AppointmentRequest.choices` as buttons. A saved preference is only suggested first.
- All doctors work the season's hours (user decision): `clinic.SUMMER` April-September,
  `clinic.WINTER` October-March, chosen by the date of the slot. Only leave differs. These constants
  are the only place for hours: replies get them live from `clinic_timings()`. Never write hours in
  `rag/documents/` (a test checks this). Tests must pass in both seasons.
- Queue order: named doctor, needed department (keyword match, else checked LLM value), saved
  preference, usual doctor, default department. Queue assignment then skips doctors on leave and balances load.
- `visible_to`: the assigned doctor. `Audience`: an escalation goes to the assigned doctor's **department** (user
  decision), or to everyone if no colleague is there today; emergencies, unassigned and overdue messages to everyone.

## Review: queue and actions (Milestone 4, `clinic.py`)
- Priority (`priority_of`) and deadline (`queue_item`) are worked out when read, never stored, so changed
  rules apply at once. Order: urgent first, then earliest deadline. Deadlines count clinic hours, except urgent.
- Every action goes through `_for_review` (may this doctor act?) and `_record` (atomic: only while
  HITL_PENDING, with its `ReviewEvent`). Reject keeps the message in the queue, so nobody is left unanswered.
- `ReviewRules` (Mongo `settings`, "Review rules" tab) can only make review stricter. Confidence limits
  stay in `.env`: one place only.
- **Files** (`functions.py`, Mongo `files`): sent as base64 inside `POST /messages` (no python-multipart), recognised by
  content (`_file_type`), at most 5 of 10 MB. Always reviewed by a doctor; `_queue_files_only` skips the LLM if there is
  no text. Never give the LLM a file name. Validate in `read_files`, not in Pydantic: a 422 echoes its input.
- `review_history` holds private notes: never add it to `MessagePatientView`.
- Leave never cancels bookings; conflicts are flagged for a person.

## Concurrency model (decided)
- API routes are `async def` using `AsyncMongoClient`; async DB helpers are
  prefixed `a` (`aget_patient`, `ainsert_message`, ...).
- The LangGraph pipeline stays **sync** and is queued with
  `BackgroundTasks.add_task(run_workflow, ...)` (Starlette threadpools it). It
  uses the **sync** helpers. Never call sync pymongo from an `async def` route.
- Startup via `lifespan` (`@asynccontextmanager`), not `@app.on_event`.

## Gotchas learned the hard way (each one burned real time)
1. **Package vs module shadowing.** If `app/llm/` (package) and `app/llm.py`
   both exist, Python imports the package and `app.llm.get_primary_model` is
   "missing" with no error. Delete old dirs when consolidating.
2. **LangGraph nodes must return a non-empty dict.** `return {}` raises
   `InvalidUpdateError`. `node_persist` returns `{"persisted": True}`.
3. **Routing functions must not mutate state.** Only a node's *returned* dict is
   a write. Compute the HITL decision inside `node_validate` and store
   `needs_hitl` + `hitl_reason`; `route_after_validate` only reads them.
4. **`SqliteSaver.from_conn_string()` is a context manager**, not a
   constructor. Use `sqlite3.connect(path, check_same_thread=False)` →
   `SqliteSaver(conn)` → `.setup()` → `graph.compile(checkpointer=...)`.
5. **`update_message` must set the flat `status` AND `$push` to
   `status_history`** in the same update. Forgetting the `$set` leaves status
   stuck while history looks right.
6. **Datetimes:** always `datetime.now(timezone.utc)`; Mongo clients use
   `tz_aware=True`. Naive-vs-aware compares don't raise — they silently never
   match (breaks double-booking detection).
7. **Embedding model and index must match.** Vectors from different models can't be mixed:
   after changing `OLLAMA_EMBEDDING_MODEL`, rerun `python -m app.rag.retriever` and restart.
   Qwen3-Embedding needs its instruction prefix on queries only.
8. **Circular import:** `app/rag/generator.py` imports `invoke_structured`
   from `app.llm`; `app/llm.py` must import `app.rag.*` only *inside* node
   functions, never at module top.
9. **De-identification:** `DATE_TIME` is intentionally NOT masked (dates are
   needed for scheduling). The *original* patient text is stored unmasked in
   `message.text`; the doctor already sees it. The real leak risk is the LLM
   echoing `<PERSON>` in its draft → the generator prompt forbids placeholders
   and addressing the patient by name.
10. **Patient API must never leak internals.** `GET /messages/{id}` uses
    `response_model=list[MessagePatientView]` (no intent/risk/
    clinical_reasoning/citations/validation).
11. **Streamlit:** the patient page has details and documents left, the chat right: oldest on top,
    message box below, patient bubbles right (user decision, replaces "newest first"). Chat messages must sit directly
    in the fixed-height container, or it stops scrolling to the end. A callback of a button inside a fragment reruns only
    the fragment: don't change widget keys used outside it there. Never `time.sleep()` + `st.rerun()` to poll. Use
    `@st.fragment(run_every="5s")`. Doctor UI: wrap submit in try/except,
    handle HTTP 409 (already resolved) with a warning + queue refresh, and show
    ONE queue item at a time (single-item triage), not N widgets. Answered messages
    are read-only expanders in the right-hand column (`GET /doctor/answered`).
    Every page where something can be added uses `list_header` (heading left, ➕ right, `st.dialog`
    form) and `list_item` rows (user decision).
12. **qwen3:8b is small and thinks by default.** Keep `reasoning=False`, `num_ctx` set, dates
    given as a lookup table, and never trust its risk score alone.
13. **Clinic hours are local time** (`CLINIC_TIMEZONE`); Mongo stores UTC. Convert with
    `settings.tz`, never treat 9 AM as 09:00 UTC.

## Dependencies — rules
- Never write `pymongo[srv]` (no such extra). Never pin `langchain-core`.
- `langchain-ollama` stays at 0.3.x (1.x needs LangChain 1.x).
- `langgraph-checkpoint-sqlite` stays 2.0.x (3.x needs a newer langgraph).
- Before changing/adding any pin: `pip install --dry-run -r requirements.txt`
  must succeed, and check Windows wheel availability on PyPI.

## Code conventions
- Type hints everywhere; Pydantic models at every boundary (CRUD takes/returns
  the model and calls `.model_dump()` itself — no mixed dict/model APIs).
- Docstrings/comments explain **why**, not what. Keep them honest.
- Fail safe: any LLM/validation failure must degrade to "a human reviews it",
  never to a crash or a silently wrong auto-reply.
- Tests are pure logic: monkeypatch/mongomock, **no network, no real LLM calls**.
  Run `pytest tests/ -v` after every change; don't hand back red tests.
- Compile-check + smoke-test the graph with mocked LLM calls after touching
  `llm.py` (cover: auto-send path, prescription→HITL path, exception→HITL path).
- Make small, reviewable commits (one concern each). Don't reformat unrelated code.

## Env vars (see `.env.example`)
`MONGODB_URI`, `MONGODB_DB_NAME`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`,
`OLLAMA_EMBEDDING_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_TIMEOUT_SECONDS`,
`CHROMA_PERSIST_DIR`, `CHECKPOINT_DB_PATH`,
`CLINIC_TIMEZONE`, `EMERGENCY_NUMBER`, `BACKEND_BASE_URL`,
`INTENT_HITL_MIN_CONFIDENCE`, `RISK_HITL_MIN_CONFIDENCE`, `RERANK_ENABLED`.

## Definition of done (Milestones 3 and 4)
`python -m app.evaluate` with the real models reports 0 unsafe automatic replies. And, from before:
The Milestone 1 flows work end to end: (1) clinic question → RAG → auto-reply,
(2) appointment request → Mongo + scheduler → reply, (3) medical/refill →
HITL → doctor approves/edits → patient sees it. Plus: each doctor has their own
leave and queue; patients can ask for a doctor or department, or save a preference; a busy
doctor leads to an alternative time or colleague; confirmations and declines are stored. All items in
`docs/REVIEW_FEEDBACK.md` are DONE or explicitly deferred; tests green.
