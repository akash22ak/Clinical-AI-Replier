# Clinic AI Replier — Milestone 1

A demo clinic messaging system: one doctor, many patients, an LLM+RAG agent
that drafts replies, and human-in-the-loop review for anything risky.

Built against the Milestone 1 TDD. Architecture:

```
Patient → Streamlit → FastAPI → LangGraph
                                   ├── MongoDB (patients, appointments, messages)
                                   ├── Presidio de-identification
                                   ├── Gemini (intent/risk classification, response generation, validation)
                                   ├── ChromaDB / RAG (clinic info)
                                   └── HITL (doctor dashboard)
```

## What's implemented (Milestone 1 success criteria)

1. **Clinic question** → Patient → RAG → LLM → Auto Response
2. **Appointment request** → Patient → MongoDB → Appointment logic → Response
3. **Medical / HITL request** → Patient → LLM Risk → HITL → Doctor → Patient

Routing policy (FR-06 + validation gap closed): a message goes to the doctor
if risk isn't LOW, OR the model's confidence is below threshold, OR the
grounding check finds an unsupported claim in the draft. See
`app/graph/routing_policy.py`.

## Prerequisites

- Python 3.11+
- MongoDB: either a local `mongod`, or a MongoDB Atlas cluster (either works,
  nothing in the code cares which -- see "Switching Mongo target" below)
- A Gemini API key ([aistudio.google.com](https://aistudio.google.com))
- Docker + Docker Compose (only needed for the occasional full-stack check
  described further down; not required for day-to-day dev)

## Day-to-day dev setup (no Docker)

```bash
# 1. Create and activate a virtualenv
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the spaCy model Presidio needs for NER-based PII detection
python -m spacy download en_core_web_lg

# 4. Configure environment
cp .env.example .env
# edit .env: set GEMINI_API_KEY, and set MONGODB_URI to either
#   mongodb://localhost:27017                        (local mongod)
#   mongodb+srv://<user>:<pw>@<cluster>.mongodb.net   (Atlas)

# 5a. If using local Mongo, start it (separate terminal)
mkdir -p data/db
mongod --dbpath ./data/db
# 5b. If using Atlas, skip this step -- just make sure your IP is
#     whitelisted in Atlas's Network Access settings

# 6. Seed demo patients + one appointment
python -m app.db.seed

# 7. Build the RAG index from app/rag/documents/*.md
python -m app.rag.chroma_store
```

## Running it (dev mode)

Three processes, three terminals (venv activated in each):

```bash
# Terminal A — backend
uvicorn app.api.main:app --reload --port 8000

# Terminal B — patient UI
streamlit run streamlit_patient.py

# Terminal C — doctor UI
streamlit run streamlit_doctor.py --server.port 8502
```

### Switching Mongo target

Only `MONGODB_URI` in `.env` changes — `app/config.py` and `app/db/mongo.py`
pass it straight to `MongoClient()` with no branching logic:

```
# local
MONGODB_URI=mongodb://localhost:27017
# Atlas
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
```

`requirements.txt` already includes `pymongo[srv]`, which pulls in
`dnspython` — required to resolve `mongodb+srv://` Atlas URIs.

## Occasional full-stack check in Docker

Everything (Mongo + backend + both Streamlit UIs) is defined in
`docker-compose.yml`. This uses its own containerized Mongo regardless of
whether your day-to-day `.env` points at local mongod or Atlas — the compose
file overrides `MONGODB_URI` to `mongodb://mongo:27017` (the container's
service name) so you don't have to edit `.env` back and forth.

```bash
# make sure .env has GEMINI_API_KEY set -- docker-compose reads it from there
docker compose up --build

# in another terminal, one-time seed + RAG index inside the running backend container
docker compose exec backend python -m app.db.seed
docker compose exec backend python -m app.rag.chroma_store
```

Then visit:
- Backend: http://localhost:8000/health
- Patient UI: http://localhost:8501
- Doctor UI: http://localhost:8502

`docker compose down` stops everything; add `-v` to also wipe the Mongo/
Chroma volumes if you want a clean slate next time.

Try each success-criteria flow:

| Try sending... | Expect |
|---|---|
| "What are your clinic timings?" | Auto-answered from RAG (LOW risk) |
| "I'd like to book an appointment" | Auto-answered with next available slot from MongoDB |
| "I have chest pain since this morning" | Routed to the Doctor Dashboard (HIGH risk) |
| "Can you renew my Lipitor?" | Routed to the Doctor Dashboard (MEDIUM risk — prescription refill) |

Patient ID for the demo: `P001`, `P002`, or `P003` (seeded in step 6).
Doctor ID: `D001`.

## Running tests

```bash
pytest tests/ -v
```

Covers the routing policy (`needs_hitl`), the deterministic appointment
scheduler (lunch-hour exclusion, Sunday hours, slot conflicts), and schema
validation — all pure/mockable, no live Mongo or Gemini calls required.

## Project layout

```
app/
  config.py              # env-driven settings
  models/schemas.py       # Patient, Appointment, Message + enums (single source of truth)
  db/                      # Mongo connection, CRUD, seed script
  appointments/scheduler.py  # FR-12 slot math (pure, deterministic)
  rag/                     # ChromaDB store + seeded clinic-info docs
  deid/presidio_wrapper.py  # FR-03 PII masking before any LLM call
  llm/                     # Gemini client, intent/risk classification,
                            # response generation, grounding validation
  graph/
    routing_policy.py       # FR-06 HITL decision rule (pure function)
    workflow.py              # LangGraph wiring of every node above
  api/main.py               # FastAPI endpoints
streamlit_patient.py         # patient chat UI (polls for async responses)
streamlit_doctor.py          # doctor HITL review dashboard
tests/                       # pytest suite
```

## Known limitations (by design, per Assumptions in the TDD)

- Single doctor, single clinic, no auth — all intentionally out of scope
  for Milestone 1.
- Background processing uses FastAPI `BackgroundTasks`, not a real queue —
  fine at demo scale, revisit if this ever needs to survive process restarts.
- The patient UI polls every 5s rather than using websockets — acceptable
  latency for a demo, would move to push-based updates for Milestone 5's
  production architecture.

## Next: Milestone 2

Per the TDD, Milestone 2 adds multi-department / multi-doctor support,
doctor schedules and availability, and doctor/department routing — without
touching Milestone 1's scope. The `doctor_id` field is already threaded
through `Appointment`, `Message.resolved_by`, and the scheduler functions
specifically so that migration doesn't require a schema rewrite.
