"""
FR-08: generate a structured draft response given the patient's message,
retrieved clinic context (RAG), and any relevant appointment info from
MongoDB. The LLM only ever proposes -- it never writes to MongoDB and never
sends anything to the patient directly (see Assumptions).
"""
from pydantic import BaseModel, Field

from app.llm.gemini_client import get_chat_model

SYSTEM_PROMPT = """You are drafting a reply from a clinic to a patient \
message. Use ONLY the provided context (clinic information and/or \
appointment info) to answer -- do not invent clinic policies, timings, or \
medical facts that aren't in the context.

If the context doesn't contain enough information to fully answer, say so \
in the draft rather than guessing.

Never provide a specific medical diagnosis or treatment plan; if the \
message requires clinical judgment, the draft should acknowledge the \
request and note that Dr. Sharma will follow up.

Return:
- draft_response: the reply text, in a warm but professional tone.
- clinical_reasoning: a short internal note (not shown to the patient) on\
  why you wrote this response.
- source_citations: which pieces of context you relied on (short strings,\
  e.g. "Clinic Timings", "Appointment record"). Empty list if none used.
"""


class ResponseGenResult(BaseModel):
    draft_response: str
    clinical_reasoning: str
    source_citations: list[str] = Field(default_factory=list)


def generate_response(
    deidentified_text: str,
    intent: str,
    context_chunks: list[str],
    appointment_info: str | None = None,
) -> ResponseGenResult:
    model = get_chat_model().with_structured_output(ResponseGenResult)

    context_block = "\n---\n".join(context_chunks) if context_chunks else "(none)"
    appt_block = appointment_info or "(no appointment context)"

    human_prompt = (
        f"Patient message: {deidentified_text}\n"
        f"Classified intent: {intent}\n\n"
        f"Clinic context (from RAG):\n{context_block}\n\n"
        f"Appointment context (from MongoDB):\n{appt_block}"
    )

    return model.invoke([("system", SYSTEM_PROMPT), ("human", human_prompt)])
