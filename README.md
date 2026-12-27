# Clinic AI Replier: Milestone 2

One clinic with several departments and doctors, and many patients. A local AI
model drafts replies to patient messages. Routine questions are answered
automatically; anything medical, risky or uncertain waits for the right doctor.

Everything runs on your computer: Ollama (`qwen3:8b` and `qwen3-embedding:8b`),
MongoDB and ChromaDB. No API keys. Use made-up patients only: there is no login yet.

## First-time setup (Windows)

You need Python 3.12 or 3.13, [Ollama](https://ollama.com) and MongoDB.

Already have an older version? See [Updating](#updating) instead.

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
first version. `python -m app.seed --reset` **deletes everything in the clinic
database** (patients, appointments, messages, doctors and departments) and starts clean.

## Updating

The same steps work from Milestone 1 or an earlier Milestone 2 zip. Close the backend and
both screens, and keep MongoDB and Ollama running. Then, in the project folder:

```bat
tar -xf "path\to\milestone2-changes.zip"
.venv\Scripts\activate
python -m app.seed
python -m app.rag.retriever
run.bat
```

`tar` overwrites the old files. `.env` and your data are kept, and old messages and
appointments are upgraded automatically (they stay with Dr. Anil Sharma, `D001`).
The index must be rebuilt because the clinic information changed.

Only if your copy still has an `app\llm\` folder (the very first version), run
`update_old_project.bat` once, right after `tar`. It **deletes** the old files, without a backup.

## Run

Double-click `run.bat`, or use three terminals:

```bat
uvicorn app.api:app --port 8000
streamlit run streamlit_patient.py
streamlit run streamlit_doctor.py --server.port 8502
```

| Page | Address |
|---|---|
| Patient screen | http://localhost:8501 |
| Doctor screen | http://localhost:8502 |
| Health check | http://localhost:8000/health |

If a port is still used by an older copy, `run.bat` starts nothing and shows the command
that stops it.

Open the health check first. It says exactly what is missing
(MongoDB, doctors, Ollama, a model or the search index), and must show
`"version": "milestone 2"`.

The first message is slow because Ollama loads the models. Without a GPU,
expect each reply to take minutes.

## Try it (patient P001, P002 or P003)

| Send | Expect |
|---|---|
| What are your clinic timings? | Answered automatically |
| I want Dr. Sharma on Monday at 2 PM | An offer; booked only after you press the button |
| The same message as another patient | Dr. Sharma's next opening, or a colleague at 2 PM |
| I need an appointment with a skin doctor | One time per dermatologist to choose from |
| Book me with Dr. Patel | Explains that this doctor isn't at the clinic |
| Please cancel my appointment | Asks you to confirm, then cancels |
| Can you renew my Lipitor? | Goes to one doctor; the reply appears once approved |
| I have chest pain since this morning | Emergency notice at once, top of every doctor's queue |

To see a message move through the doctor screen: send the Lipitor message, open the doctor
screen, choose the doctor named in the patient's chat, press **Refresh**, then
**Approve & send**. The message moves from the left section to the right one.

## The screens

**Patient screen**
- Send messages and read the conversation, which updates by itself every 5 seconds.
- Appointment offers have one button per time, plus **No, thanks**.
- *Our doctors and my preference* lists everyone's hours and saves a preferred doctor or
  department, used when a message doesn't name one.

**Doctor screen** (choose a doctor at the top)
- **Messages**, in two sections:
  - *In queue* (left): messages waiting for an answer, one at a time, most urgent first.
    Approve the AI draft or edit it. Editing removes an appointment offer.
  - *Answered* (right): the last 50 messages this doctor answered, newest first. Open one
    to see the patient's message, the answer sent, and the patient's reply to an offer.
  - Press **Refresh** to see new messages.
- **Schedule and leave**: upcoming appointments, weekly hours and leave.
- **Clinic setup**: add or edit doctors, deactivate them, add departments.

## What is stored, and where

| Where | What |
|---|---|
| MongoDB `messages` | Patient messages, AI drafts, final answers, who answered, and offers with the patient's "Yes, book..." or "No, thanks." and the result, all with times |
| MongoDB `appointments` | Bookings, each with a history of being booked, moved or cancelled |
| MongoDB `doctors`, `departments`, `patients` | Hours, leave, departments, saved preferences |
| `chroma_store` folder | Search index of the clinic information |
| `checkpoints.sqlite` | Progress of the AI steps, with personal details masked |

Chats are permanent: they survive a restart, and only `python -m app.seed --reset` or
deleting the database removes them.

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
- **Always sent to a doctor:** refills, medicine questions, symptoms, medical
  advice, unclear messages, risk above LOW, low confidence, or an unsupported draft.
- **Emergency wording** is matched by fixed rules, so it works even if Ollama is down.
- **Which doctor:** the one the patient names, else the department they need, else their
  saved preference, else their usual doctor, else General Medicine. If several fit, the
  preferred or usual doctor comes first, then the one with the fewest waiting messages.
  Doctors on leave today are skipped if someone else can answer.
- **Who sees it:** the assigned doctor. Urgent and unassigned messages are shown to everyone.
- **Appointment replies** are fixed text, and nothing changes until the patient confirms.
- **Any failure** sends the message to a doctor.

## Known limits

- No login: anyone who types a patient ID can read those messages, and anyone can use
  the doctor screen and its setup tab.
- The doctor screen shows new messages only after **Refresh**.
- Each message is handled on its own; replies like "yes please" have no context.
- New leave or hours never cancel bookings. Conflicts are flagged on the doctor screen,
  but patients are not told automatically.
- Doctor names count only with "Dr."/"doctor", as a full name, or like "Rao madam";
  a surname alone might be the patient's own.
- Run a single backend process: a restart hands unfinished messages to a doctor.
- Medical record and insurance numbers aren't masked yet (their formats are needed).

## Files

| File | Purpose |
|---|---|
| `app/config.py`, `app/data.py` | Settings; all schemas |
| `app/functions.py`, `app/seed.py` | MongoDB messages and patients; demo data |
| `app/clinic.py` | Departments, doctors, hours, leave, doctor choice, appointments |
| `app/deid.py` | Masks personal details |
| `app/llm.py` | Ollama calls, classification, review policy, pipeline |
| `app/rag/` | Clinic information search and reply drafting |
| `app/api.py` | Backend |
| `streamlit_patient.py`, `streamlit_doctor.py` | Screens |
