# Clinic AI Replier: Milestone 1

One clinic, one doctor, many patients. A local AI model drafts replies to
patient messages. Routine questions are answered automatically; anything
medical, risky or uncertain waits for the doctor.

Everything runs on your computer: Ollama (`qwen3:8b` and `qwen3-embedding:8b`),
MongoDB and ChromaDB. No API keys. Use made-up patients only: there is no login yet.

## First-time setup (Windows)

You need Python 3.12 or 3.13, [Ollama](https://ollama.com) and MongoDB.
**Extract into a new, empty folder**, not over the first version: an old
`app\llm\` folder would silently hide the new `app\llm.py`.

```bat
ollama pull qwen3:8b
ollama pull qwen3-embedding:8b

py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_lg
copy .env.example .env

rem Start MongoDB in another window, unless it already runs as a service:
rem   mkdir data\db
rem   mongod --dbpath data\db

python -m app.seed
python -m app.rag.retriever
```

If `app.seed` reports two bookings for the same slot, the database is from the
first version. `python -m app.seed --reset` **deletes all patients, appointments
and messages** and starts clean.

## Run

Double-click `run.bat`, or use three terminals:

```bat
uvicorn app.api:app --port 8000
streamlit run streamlit_patient.py
streamlit run streamlit_doctor.py --server.port 8502
```

Open http://localhost:8000/health first. It says exactly what is missing
(MongoDB, Ollama, a model or the search index).

The first message is slow because Ollama loads the models. Without a GPU,
expect each reply to take minutes.

## Try it (patient P001, P002 or P003; doctor D001)

| Send | Expect |
|---|---|
| What are your clinic timings? | Answered automatically |
| I'd like an appointment tomorrow at 2 PM | An offer; booked only after you press **Book this time** |
| Please cancel my appointment (P001) | Asks you to confirm, then cancels |
| Can you renew my Lipitor? | Goes to the doctor; the reply appears once approved |
| I have chest pain since this morning | Emergency notice at once, top of the doctor's queue |

## Tests

```bat
pytest tests -v
```

They need no Ollama or MongoDB. `test_deid.py` uses the real masking model and
is skipped if that isn't installed.

## How a message is handled

```
fetch_context + deidentify -> classify -> appointment_lookup or rag_retrieve
    -> validate -> auto-send or doctor queue -> save
```

- **The model never acts.** It classifies, extracts and drafts. Code decides.
- **Always sent to the doctor:** refills, medicine questions, symptoms, medical
  advice, unclear messages, risk above LOW, low confidence, or an unsupported draft.
- **Emergency wording** is matched by fixed rules, so it works even if Ollama is down.
- **Appointment replies** are fixed text, and nothing changes until the patient confirms.
- **Any failure** sends the message to the doctor.

## Known limits

- No login: anyone who types a patient ID can read those messages.
- Each message is handled on its own; replies like "yes please" have no context.
- Run a single backend process: a restart hands unfinished messages to the doctor.
- Medical record and insurance numbers aren't masked yet (their formats are needed).

## Files

| File | Purpose |
|---|---|
| `app/config.py`, `app/data.py` | Settings; all schemas |
| `app/functions.py`, `app/seed.py` | MongoDB, appointment rules; demo data |
| `app/deid.py` | Masks personal details |
| `app/llm.py` | Ollama calls, classification, review policy, pipeline |
| `app/rag/` | Clinic information search and reply drafting |
| `app/api.py` | Backend |
| `streamlit_patient.py`, `streamlit_doctor.py` | Screens |
