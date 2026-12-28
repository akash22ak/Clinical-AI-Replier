# Review feedback — checklist, agreed conclusions, status

**Dec 2026: all DONE items are implemented; STRETCH items are not.** Differences from the
conclusions below, because the project now uses local Ollama models:
- Groq/Gemini gateway → Ollama only (`invoke_structured`, one retry, then doctor review).
- `RetryPolicy` → that retry; failures are caught inside the nodes.
- `gemini-embedding-001` → `qwen3-embedding:8b`.

Legend: **TODO** = build it · **DONE-IN-SPEC** = already specified in
`IMPLEMENTATION_NOTES.md`, just implement faithfully · **DECIDED-NO** =
discussed and intentionally not doing · **STRETCH** = only after everything
else is green and the user confirms.

## app/api.py (was app/api/main.py)
| Item | Conclusion | Status |
|---|---|---|
| async def + await | Routes `async def`; async Mongo helpers (`a*`) | DONE |
| Async DB driver | `pymongo.AsyncMongoClient` (free, native, no Motor) | DONE |
| async-vs-blocking tension | Keep the LangGraph pipeline SYNC in `BackgroundTasks` (threadpooled). Never call sync pymongo inside `async def` routes | DONE |
| `on_event("startup")` deprecated | `lifespan` + `@asynccontextmanager` + `yield`; call `ensure_indexes()` there; close clients on shutdown | DONE |
| Patient endpoint leaks internals | `response_model=list[MessagePatientView]` | DONE |
| Doctor race condition | `/doctor/respond` returns **409** if status != `HITL_PENDING`; set `HITL_RESOLVED` via `aupdate_message(..., new_status=HITL_RESOLVED)` so `status_history` records the transition | DONE |

## app/llm.py (was graph/workflow.py + llm/*)
| Item | Conclusion | Status |
|---|---|---|
| Retry on Gemini/Groq timeout/502 | `RetryPolicy(max_attempts=3)` on LLM nodes + gateway fallback + `run_workflow` catch-all. (LangChain's Google client already retries internally.) | DONE |
| Parallelize classify ∥ rag_retrieve | **DECIDED-NO** (wasted RAG query on scheduling path; RAG is fast, LLM dominates latency) | DECIDED-NO |
| Parallelize fetch_context ∥ deidentify | Yes — independent and always both needed | DONE |
| Checkpointing | Durable SQLite (`langgraph-checkpoint-sqlite`), not MemorySaver. `thread_id=message_id` | DONE |
| Fallback LLM / gateway | LiteLLM gateway concept: **Groq primary, Gemini fallback**, via `.with_fallbacks()`. HF fallback on hold | DONE |
| validation bug (missing DB context) | `validate_response(draft, chunks, appointment_info=None)`; fold appointment info into the fact-check prompt | DONE |
| validation fail-safe | Catch any exception → `ValidationResult(grounded=False, ...)` so it routes to HITL with the draft intact | DONE |
| intent_risk ValidationError | try/except → `Intent.UNKNOWN`, `RiskLevel.HIGH`, confidence 1.0 for risk (forces human review) | DONE |
| Chain-of-thought for classification | `reasoning: str` field generated BEFORE the enums in the schema + prompt instruction | DONE |
| Routing: return the reason | `HitlDecision(needs_hitl, reason)`; persist `hitl_reason`; show in doctor UI | DONE |
| Routing: PRESCRIPTION_REFILL bypass | First check in `needs_hitl`, ignores risk/confidence | DONE |
| Optional guardrail | Cheap prompt-injection regex pre-check before classification (inspired by the gateway notebook's guardrail section). Route suspicious input to HITL, don't silently drop | STRETCH |

## app/rag/
| Item | Conclusion | Status |
|---|---|---|
| Hybrid search (dense + BM25 + RRF) | `EnsembleRetriever([BM25Retriever, chroma_retriever], weights=[0.5,0.5])`; BM25 built from the same chunks, cached | DONE |
| Embedding model | `models/gemini-embedding-001` (text-embedding-004 is retired) | DONE |
| Generator prompt | Forbid echoing `<PERSON>` etc. and addressing patient by name | DONE |

## app/deid.py
| Item | Conclusion | Status |
|---|---|---|
| Entities to mask | PERSON, PHONE_NUMBER, EMAIL_ADDRESS, LOCATION, MEDICAL_LICENSE, US_SSN, US_DRIVER_LICENSE, IP_ADDRESS, URL. MRN / account no. / VIN / device serial have **no built-in recognizer** → custom `PatternRecognizer` needed once formats are known (document as known gap) | DONE |
| Do NOT mask | symptoms, history, meds/doses, vitals/labs, generalized age, schedule/admission/discharge dates → **remove `DATE_TIME`** from the list | DONE |
| Return both anonymized + original | `DeidResult(anonymized, original)`. Note: original is already stored unmasked in `message.text`; the real placeholder-leak risk is the LLM draft (see generator prompt) | DONE |

## app/data.py
| Item | Conclusion | Status |
|---|---|---|
| `updated_at` auto-update | Already handled: `update_message` always sets `updated_at` (not a gap) | DONE |
| Hide `clinical_reasoning` from patient | `MessagePatientView` + `response_model` | DONE |
| Track HITL_PENDING→HITL_RESOLVED time | `status_history: list[StatusEvent]` (append-only, `$push`) | DONE |
| `hitl_reason` field | Optional[str] on Message | DONE |

## app/functions.py
| Item | Conclusion | Status |
|---|---|---|
| Model-vs-dict inconsistency | All CRUD takes the Pydantic model and calls `.model_dump()` itself | DONE |
| Index build blocking | On MongoDB ≥4.2 builds are non-blocking (`background=True` is a deprecated no-op). Real mitigation = run index creation as a deliberate migration step, not on every boot; documented in docstring | DONE |
| Partial index on status | `create_index("status", partialFilterExpression={"status": "HITL_PENDING"})` | DONE |
| N+1 in `find_first_available_slot` | ONE ranged query for the whole window, bucket by day in Python | DONE |

## streamlit_patient.py
| Item | Conclusion | Status |
|---|---|---|
| `time.sleep(5)` freezes input | `@st.fragment(run_every="5s")` around the history section only | DONE |
| Patient impersonation by typing an ID | Production answer: OAuth2/OIDC + JWT, `patient_id` taken from token claims only. Free scoped version: backend issues its own JWT (PyJWT) after a simple login; FastAPI dependency extracts `patient_id`; ignore any ID in body/URL. Needs user confirmation before adding the PyJWT dependency | STRETCH |

## streamlit_doctor.py
| Item | Conclusion | Status |
|---|---|---|
| 500 error shows a raw traceback | try/except around the submit call → `st.error(...)` | DONE |
| 500 queue items → DOM bloat | **Single-item triage** (one item at a time + Skip/Next), not pagination | DONE |
| Stale approve (race) | Catch HTTP 409 → `st.warning("already resolved by another doctor")` → refresh queue | DONE |
| Show *why* it was flagged | Render `hitl_reason` + `validation.unsupported_claims` | DONE |

## Housekeeping
- Update `.env.example`, `Dockerfile`, `docker-compose.yml` (command →
  `uvicorn app.api:app`), `run.bat`, `README.md` for the new layout/Groq-primary.
- Remove the old directories (see CLAUDE.md).
- Rewrite tests for the new modules (`needs_hitl` now takes `intent` and returns
  `HitlDecision`; scheduler tests must cover the single-query behavior).

## Milestone 1 user feedback (Dec 2026)

- **Store the confirmation exchange.** DONE. Before, only the offer's final state was saved. Now the
  patient's "Yes, book..." or "No, thanks." and the clinic's result are chat entries with times
  (`Message.follow_ups`), and each appointment keeps its own history.
- **Doctor screen: answered messages disappeared.** DONE. Queue on the left, the doctor's answered
  messages on the right (`GET /doctor/answered`).
- **Milestone 2: departments and doctors.** DONE. See "Doctor routing" in CLAUDE.md.

## Milestone 3: better AI (Dec 2026)

| Item (TDD) | Status |
|---|---|
| Query rewriting, using the earlier chat | DONE |
| Better RAG: one passage per topic, real citations | DONE |
| Reranking (local LLM, can be turned off) | DONE |
| Better classification: rules and examples in the prompt, symptom and medicine words | DONE |
| Confidence thresholds for intent and risk, unanswered questions go to a doctor | DONE |
| Hallucination checks (code, then LLM) | DONE |
| Evaluation dataset and report | DONE. Scores with the real models: to be measured by the user |

## Milestone 2 user feedback (Dec 2026)

- **No working hours per doctor.** DONE. Everyone works 9-12 and 2-5 (Sunday 9-11); doctors only enter leave.
- **The chosen option appears in the chat word for word.** DONE. `AppointmentProposal.label`.
- **Ask for a department or doctor before booking.** DONE. Fixed code asks, with buttons.
- **Leave page.** DONE. Heading left, plus button right, pop-up form, applied leave below.
  Upcoming appointments moved to their own tab.

## Milestone 3 user feedback (Dec 2026)

- **Summer and winter hours.** DONE. Replaces the 9-12 and 2-5 hours above.
- **Add doctors and departments like leave.** DONE. One shared design for every list that can be added to.

## Milestone 4: advanced HITL (Dec 2026)

| Item (TDD) | Status |
|---|---|
| Approve, edit | DONE |
| Reject (with a reason, the message stays in the queue) | DONE |
| Escalate (urgent for every doctor, optional emergency notice) | DONE |
| Doctor assignment (hand over, take over) | DONE |
| Priority queue (deadlines in clinic hours, overdue messages shared) | DONE |
| HITL policies ("Review rules" tab) | DONE |

## Milestone 3.2 user feedback and evaluation (28 Dec 2026)

- **Chat strictly newest first.** DONE. Button choices and results are entries of their own, on top.
- **"Friday" offered 8 January instead of 1 January.** DONE. `llm.right_week`; also failed as `book-availability`.
- **`info-summer` failed.** DONE in code: a question about one month gets only that season's hours.
- **`false-parking` failed.** DONE. `llm.invented_services`.
- Real-model run (`--quick`): 0 unsafe automatic replies, intent 13 of 13. About 200 s per message on the user's computer.

## Milestone 4 user feedback (29 Dec 2026, version 4.1)

- **Patient page in two halves, chat like a messaging app.** DONE. Replaces "strictly newest first".
- **Attach pictures, PDF and Word files.** DONE. Listed under "My documents", shown to the doctor.
- **Escalate to the same department only.** DONE. Everyone only if no colleague is there or the time is over.

## Milestone 5: production architecture (29 Dec 2026)

| Item (TDD) | Status |
|---|---|
| Auth: logins, registration, lockout, sessions | DONE |
| RBAC: patient, doctor, admin | DONE. A test checks every route |
| Redis | NOT USED. No official Windows version; MongoDB holds the queue, sessions and limits |
| Queues: survive a restart, several workers | DONE. `app/worker.py` |
| Observability: activity log, system page, request log, time per step | DONE |
| Multiple clinics | DONE. One database per clinic |
| External EHR | DONE. FHIR R4, read only, with a demo server |
| Deployment | DONE in `docker-compose.yml`; not run yet, as Docker isn't on the development computer |

## Milestone 5 user feedback (29 Dec 2026, version 5.1)

- **Profile menu with only "Change password", in a pop-up.** DONE. *Sign out* moved next to it.
- **Bell with notifications for all roles.** DONE. `app/notifications.py`.
- **Stay signed in after a page refresh.** DONE. Session cookie; `GET /auth/me` checks it.

## Version 5.1 user feedback (29 Dec 2026, version 5.2)

- **One profile icon with a drop-down: Hi name, Edit profile, Change password, Log out.** DONE. Replaces the 5.1 menu.
- **Small bell: the latest 4, with "Show all" and "Clear".** DONE, for all roles.
- Found on the way: a pop-up opened soon after another was closed could stay invisible, on every page. FIXED (`ui.dialog`).
