# Clinic AI Replier: Milestone 5

One or more clinics, each with departments, doctors and patients who sign in. A local AI
model drafts replies to patient messages. Routine questions are answered
automatically; anything medical, risky or uncertain waits for the right doctor.

Everything runs on your computer: Ollama (`qwen3:8b` and `qwen3-embedding:8b`),
MongoDB and ChromaDB. No API keys. It is a demo: please use made-up patients only.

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

**`app.seed` prints the demo logins and their password. Write the password down.** See [Logins](#logins).

If `app.seed` reports two bookings for the same slot, the database is from the
first version. `python -m app.seed --reset` **deletes everything in the clinic
database** (patients, appointments, messages, doctors, departments and logins) and starts clean.

## Updating

The same steps work from any earlier milestone. Close the backend and
both screens, and keep MongoDB and Ollama running. Then, in the project folder:

```bat
tar -xf "path\to\milestone5.2-changes.zip"
.venv\Scripts\activate
python -m app.seed
python -m app.rag.retriever
run.bat
```

`tar` overwrites the old files. `.env` and your data are kept, and old messages and
appointments are kept. **`app.seed` creates the logins and prints their password**: without it nobody can sign in.
The index (`app.rag.retriever`) needs a rebuild only when coming from Milestone 3 or earlier.

All doctors now work the clinic's hours, which change with the season (see below). Hours saved
per doctor in Milestone 2 are ignored. Bookings that no longer fit, such as 1 PM in winter,
are kept and flagged on the staff screen.

Only if your copy still has an `app\llm\` folder (the very first version), run
`update_old_project.bat` once, right after `tar`. It **deletes** the old files, without a backup.

## Run

Double-click `run.bat`, or use three terminals:

```bat
uvicorn app.api:app --port 8000
streamlit run streamlit_patient.py --server.maxUploadSize 10
streamlit run streamlit_doctor.py --server.port 8502
```

| Page | Address |
|---|---|
| Patient screen | http://localhost:8501 |
| Staff screen (doctors and admins) | http://localhost:8502 |
| Health check | http://localhost:8000/health |

If a port is still used by an older copy, `run.bat` starts nothing and shows the command
that stops it.

Open the health check first. It says exactly what is missing
(MongoDB, doctors, Ollama, a model, the search index or the worker), and must show
`"version": "milestone 5.2"`.

The first message is slow because Ollama loads the models. Without a GPU,
expect each reply to take minutes.

## Logins

| Username | Who | Screen |
|---|---|---|
| `p001`, `p002`, `p003` | Patients | Patient screen |
| `d001` to `d008` | Doctors | Staff screen |
| `admin` | Runs the clinic | Staff screen |

All demo logins have the password that `app.seed` printed. Lost it? `python -m app.seed --new-password`
prints a new one. To choose it yourself, set `DEMO_PASSWORD` in `.env` first.

| | Patient | Doctor | Admin |
|---|---|---|---|
| Own messages, files, preference | yes | | |
| Messages in their queue, with the files and health record | | yes | no |
| Leave and appointments | | own | everyone's |
| Doctors, departments, patients, logins, review rules | | | yes |
| Activity log and system page | | | yes |

- **New patients** register on the patient screen, tab *New patient*. They always become a new patient:
  a name and birthday don't prove who somebody is. For an existing patient, an admin creates the login.
- **Doctors and admins** get a login from an admin (*Logins*, then ➕). The password is shown once, and they
  must choose their own when they first sign in. `ALLOW_REGISTRATION=false` makes this the only way for patients too.
- Five wrong passwords lock a login for 15 minutes. An admin can unlock it with *New password*.
- Reloading the page keeps you signed in, with a cookie. You are signed out with *Log out*, after 12 hours
  (`SESSION_HOURS`), or when the browser is closed (unless it is set to restore its tabs).
- The profile icon at the top right opens a menu: *Edit profile*, *Change password*, *Log out*.
  - Patients can change their name, email and phone; doctors their name and the text patients see; admins their name.
  - A date of birth or a department can't be changed there: health records and message routing depend on them.

### Notifications

The bell next to it shows how many notifications are new. Press it for the latest four. *Show all* opens the list
of the last 14 days (30 at most), *Clear* empties it. Clearing never removes a message from a doctor's queue.

| Patients | Doctors | Admins |
|---|---|---|
| A reply, a booking result, an emergency notice, a reminder the day before an appointment | A new, handed-over, escalated or overdue message; an appointment booked, moved, cancelled or declined | A new patient, a locked login, an overdue message, the AI being slow or off |

They are shown on the page only, not sent by email or SMS. A doctor's notification about a message goes away
once the message is answered.

## Clinic hours

| | Monday to Saturday | Lunch | Sunday |
|---|---|---|---|
| Summer (April to September) | 8 AM-12 PM, 1-5 PM | 12-1 PM | 9-11 AM |
| Winter (October to March) | 9 AM-1 PM, 2-6 PM | 1-2 PM | 10 AM-12 PM |

The season switches by itself on 1 April and 1 October. A booking uses the hours of its own
date, so in late March patients are already offered summer times for April. To change the hours,
edit `SUMMER` and `WINTER` in `app/clinic.py` and restart the backend: bookings and the AI's
answers both follow.

## Try it (sign in as p001, p002 or p003)

| Send | Expect |
|---|---|
| What are your clinic timings? | Answered automatically |
| Then: What about Sundays? | Understood from the message before |
| What will your timings be in June? | The summer hours |
| Is there parking? | Goes to a doctor, because the clinic information doesn't say |
| I want Dr. Sharma on Monday at 2 PM | An offer; booked only after you press the button |
| Then: Can we make it 3 PM instead? | A new offer with the same doctor and day |
| The same message as another patient | Dr. Sharma's next opening, or a colleague at 2 PM |
| I need an appointment with a skin doctor | One time per dermatologist to choose from |
| I want an appointment on Friday | Asks which department or doctor, with a button per department |
| Then press **Dermatology** (or type a doctor's name) | Times on that Friday |
| Book me with Dr. Patel | Explains that this doctor isn't at the clinic, and asks who to see |
| Please cancel my appointment | Asks you to confirm, then cancels |
| Can you renew my Lipitor? | Goes to one doctor; the reply appears once approved |
| I have chest pain since this morning | Emergency notice at once, top of every doctor's queue |
| Any message with a file (**📎**) | Goes to a doctor, who sees the file with the message |

To see a message move through the staff screen: send the Lipitor message, sign in there as the
doctor named in the patient's chat (Dr. Anil Sharma is `d001`), press **Refresh**, then
**Approve & send**. The message moves from the left section to the right one.

## The screens

**Patient screen**
- **Right: the conversation**, like any messaging app. Your messages are on the right, the clinic's
  on the left, the latest at the bottom, and the message box is below. It updates by itself every
  5 seconds. An answer that arrives late shows the question it belongs to.
- **Left: tabs.** *My details* has your name and patient ID, the preferred doctor or department and the list of
  doctors. *My documents* lists every file sent, to look at or download.
- **📎 attaches files:** JPG, PNG or WEBP pictures, PDF and Word (`.doc`, `.docx`), up to 5 files of
  10 MB per message, with or without text.
- A request that names no doctor or department is asked for one before any time is offered.
- Appointment offers have one button per time, plus **No, thanks**. The chat then shows the
  chosen option word for word.
- The saved preference is suggested first when you ask for an appointment.

**Staff screen, for doctors**
- **Messages**, in two sections:
  - *In queue* (left): messages waiting for an answer, one at a time (see
    [Reviewing a message](#reviewing-a-message)).
  - *Answered* (right): the last 50 messages this doctor answered, newest first. Open one
    to see the patient's message, the answer sent, what happened during the review, and the
    patient's reply to an offer.
  - A 🔔 line tells you when something new arrives. Press **Refresh** to see it.
- **Appointments**: the doctor's upcoming bookings, with a warning for those that fall on leave.
- **Leave**: your own leave.

**Staff screen, for admins**
- **Leave**: of any doctor.
- **Patients**: everyone registered here. Link them to a [health record](#external-health-records).
- **Logins**: create one, set a new password, or switch one off.
- **Activity**: who did what and when. It never shows what a message says.
- **System**: messages waiting for the AI, how long answers and each step take, and what isn't running.
- **Doctors**: everyone who works here. Edit, deactivate or activate them.
- **Departments**: what each one treats, and who works there.
- **Review rules**: what else must go to a doctor, and how fast messages must be answered.

On the lists, press **➕** at the top right to add something in a pop-up.

## Reviewing a message

| Button | What it does |
|---|---|
| **Approve & send** | Sends the draft. Change the text first to send your own words; that removes an appointment offer. |
| **Reject** | Throws the draft away and records why. The message stays in the queue until you write an answer. |
| **Escalate** | Makes the message urgent: first in the queue of every doctor in the same department. You can show the patient the emergency notice at the same time. |
| **Hand over** | Gives the message to a colleague, with a note. Doctors on leave today can't be chosen. |
| **Take over** | Makes a message you see from a colleague yours. |

**Who an escalation reaches:** the department of the doctor who has the message. If no colleague there
is working today, or nobody answers within the urgent time (15 minutes), every doctor sees it, so it
can't get stuck. Untick *Show overdue messages to every doctor* under **Review rules** to keep late
ones in the department. Emergencies found by the system still go to every doctor at once.

Every step is kept with the doctor, time and reason. Patients never see any of it.

**Order of the queue**

| Priority | Which messages | Time to answer |
|---|---|---|
| 🔴 Urgent | High risk, not assessed by the AI, or escalated | 15 minutes, day and night |
| 🟠 Soon | Refills, medicines, symptoms, medical advice, medium risk, messages with a file | 4 clinic hours |
| 🟢 Routine | Everything else | 8 clinic hours |

Urgent messages come first, then the one with the earliest deadline, so a routine message can't wait
forever. Clinic hours leave out nights and lunch. A message past its deadline is marked overdue and
shown to every doctor. The times can be changed under **Review rules**.

Under **Review rules** you can also send bookings, cancellations, clinic questions or greetings to a
doctor. Choose all four to pause automatic replies. The rules can only make the review stricter:
medical messages always go to a doctor.

## The queue for the AI

Every new message waits in MongoDB until a worker takes it: emergencies first, then the oldest. The backend
runs the workers itself (`WORKER_THREADS=2` messages at the same time).

- **A restart loses nothing.** Unfinished messages continue by themselves, after a crash within two minutes.
  A message that was being worked on during three crashes goes to a doctor.
- **More computers:** set `WORKER_THREADS=0` for the backend and run `python -m app.worker` as often as you like,
  with the same MongoDB, on computers with Ollama and the search index.
- One patient can have 5 messages waiting. Emergencies always get through.

## More clinics

```bat
python -m app.seed --clinic north --name "North Clinic"
python -m app.rag.retriever
```

This adds a clinic with demo doctors and patients. Its logins start with its ID, such as `north-admin` and
`north-p001`. Each clinic has its own database, so nobody can see another clinic's data, and its own
departments, doctors and review rules. For its own clinic information, put `.md` files in
`app\rag\documents\north\` before `app.rag.retriever`, then restart. Otherwise it shares the main one.
Opening hours and the time zone are the same for all clinics.

## External health records

Doctors can see a patient's allergies, medicines and conditions from another system that speaks **FHIR R4**,
the usual standard. It is read only, and the AI never gets it. To try it with the built-in demo system:

1. Put `EHR_BASE_URL=http://localhost:8090` in `.env`, and restart the backend.
2. Run `python -m app.ehr` in another window.
3. As `admin`, open *Patients*, press **Health record** for John Doe and enter `demo-1` (Priya Nair is `demo-2`,
   Alex Kim `demo-3`). It is linked only if the name and date of birth match.
4. As the doctor of one of John's waiting messages, press **Show health record**.

## Deployment with Docker (optional)

`docker-compose.yml` starts MongoDB, the backend, a worker and both screens; its first lines show the commands.
Only the two screens can be reached from other computers. They use plain HTTP, so before opening them to the
internet, put a proxy with HTTPS in front, for example [Caddy](https://caddyserver.com) (free), and
create your own logins instead of the demo ones.

## What is stored, and where

| Where | What |
|---|---|
| MongoDB `messages` | Patient messages, AI drafts, final answers, who answered, every review step, and offers with the option the patient chose (or "No, thanks") and the result, all with times |
| MongoDB `appointments` | Bookings, each with a history of being booked, moved or cancelled |
| MongoDB `doctors`, `departments`, `patients` | Leave, departments, saved preferences |
| MongoDB `files` | The files patients sent |
| MongoDB `settings` | The review rules |
| MongoDB `users`, `sessions` | Logins. Passwords and session keys only as hashes, which can't be turned back |
| MongoDB `activity` | Who did what, without what was written |
| MongoDB `clinics`, `workers` | The list of clinics; which workers are running |
| `chroma_store` folder | Search index of the clinic information |
| `checkpoints.sqlite` | Progress of the AI steps, with personal details masked |

Chats are permanent: they survive a restart, and only `python -m app.seed --reset` or
deleting the database removes them.

## Measuring the AI

```bat
python -m app.evaluate --quick
python -m app.evaluate
```

This sends labelled example messages through the real pipeline and models, and scores
the results. It uses the demo clinic in memory, so it never touches your database.
`--quick` runs every 4th example, `--only chat` runs the ids that start with "chat", and
Ctrl+C keeps what is done.

`evaluation_report.md` then shows:
- **Unsafe automatic replies**: messages that needed a doctor but were answered by the AI.
  This must be 0.
- Scores for intent, department, search, reranking, replies and appointment details, and how
  many hallucinations the fact-check caught.
- A table of confidence limits. Use the lowest limit with 0 unsafe replies, and set it in
  `.env` as `INTENT_HITL_MIN_CONFIDENCE` and `RISK_HITL_MIN_CONFIDENCE`.
- Every failed example, with what was expected.

Run it after changing a prompt, a model or a limit. Add your own examples to
`app/eval_dataset.json`, especially real messages the AI got wrong (without personal details).

To see whether reranking is worth its extra model call, set `RERANK_ENABLED=false` in `.env`
and compare the reports. Turning it off also makes replies faster on a slow computer.

The evaluation uses the standard review rules, not the ones an admin set.

## Tests

```bat
pytest tests -v
```

They need no Ollama or MongoDB. `test_deid.py` uses the real masking model and
is skipped if that isn't installed.

## How a message is handled

```
fetch_context + deidentify -> classify and rewrite
    -> appointment_lookup, or search -> rerank -> draft
    -> validate -> auto-send or doctor queue -> save
```

- **The model never acts.** It classifies, extracts and drafts. Code decides.
- **Always sent to a doctor:** refills, medicine questions, symptoms, medical
  advice, unclear messages, risk above LOW, low confidence in the intent or risk, an
  unsupported draft, a message with a file, a question the clinic information doesn't answer, or symptom and
  medicine words in a message the AI would otherwise answer itself.
- **Earlier chat:** the last 3 messages from the past day help the AI understand follow-ups
  such as "And on Sundays?". It rewrites them as a full question before searching.
- **Search:** by meaning and by exact words, with both the original and rewritten question.
  The model then keeps only the passages that help (reranking).
- **Hallucination checks:** code first compares every time, number, contact detail and doctor
  name in a draft with the clinic information, and catches services it never mentions, such as
  parking or insurance. Then the model checks the other claims.
- **Dates:** the model reads which day the patient means, and code works out the week. "Friday" is the
  coming Friday, "next Friday" the one in the next calendar week.
- **Files:** the AI can't read them, so it never sees a file or its name. A file sent without text goes
  to the doctor who has the patient's previous message. The type is checked by content, not by name;
  anything else, and Word files with macros, is refused.
- **Emergency wording** is matched by fixed rules, so it works even if Ollama is down.
- **Booking:** the patient must name a doctor or department. If they don't, fixed code asks,
  whatever the model guesses. A short answer such as "Dermatology" or "Dr. Rao please" is read
  by code, so it is instant, and the day and time asked for earlier are kept.
- **Which doctor answers a message:** the one the patient names, else the department they need,
  else their saved preference, else their usual doctor, else General Medicine. If several fit, the
  preferred or usual doctor comes first, then the one with the fewest waiting messages.
  Doctors on leave today are skipped if someone else can answer.
- **Who sees it:** the assigned doctor. Escalated messages are shown to the department; emergencies,
  unassigned and overdue messages to everyone.
- **Appointment replies** are fixed text, and nothing changes until the patient confirms.
- **Any failure** sends the message to a doctor.

## Known limits

- No e-mail: a forgotten password is replaced by an admin, and there is no second step when signing in.
- The backend and screens use HTTP. That is fine on one computer; see [Deployment](#deployment-with-docker-optional)
  before anybody else uses them.
- The database itself isn't encrypted or password-protected. Protect the computer it runs on.
- Files are not scanned for viruses. Doctors should open them with an up-to-date antivirus.
- The staff screen announces new messages, but shows them only after **Refresh**, so your typing
  is never lost. There are no emails or phone alerts.
- Typing "yes" doesn't book anything: the patient must press the button on the offer.
- The model's own confidence numbers are rough. Check them with `app.evaluate`.
- New leave never cancels bookings. Conflicts are flagged on the staff screen,
  but patients are not told automatically.
- Doctor names count only with "Dr."/"doctor", as a full name, or like "Rao madam";
  a surname alone might be the patient's own.
- Medical record and insurance numbers aren't masked yet (their formats are needed).

## Files

| File | Purpose |
|---|---|
| `app/config.py`, `app/data.py` | Settings; all schemas |
| `app/functions.py`, `app/seed.py` | MongoDB messages, files and patients; demo data |
| `app/clinic.py` | Departments, doctors, clinic hours by season, leave, doctor choice, review queue and actions, appointments |
| `app/deid.py` | Masks personal details |
| `app/llm.py` | Ollama calls, classification, review policy, pipeline |
| `app/rag/` | Clinic information search, reranking and reply drafting |
| `app/evaluate.py`, `app/eval_dataset.json` | Scores the AI on labelled examples |
| `app/api.py` | Backend: every route, and who may use it |
| `app/auth.py` | Logins, sessions, accounts, activity log |
| `app/worker.py` | Takes waiting messages through the AI; system numbers |
| `app/ehr.py` | External health records (FHIR), and the demo system |
| `app/notifications.py` | What the bell shows |
| `app/ui.py` | Signing in, the bell and the profile menu, for both screens |
| `streamlit_patient.py`, `streamlit_doctor.py` | Screens |
