"""
FR-09: Response Validation.

A second, independent LLM call that checks whether draft_response makes any
factual claim that isn't supported by the supplied context. This is the
grounding/hallucination check referenced in the architecture diagram
(Response Validation -> Auto Response | HITL).

Deliberately a *separate* call from response_gen rather than asking the same
call to "self-grade" -- a fresh pass with only the draft + context as input
is a meaningfully stronger check than trusting the generator's own judgment.
"""
from app.llm.gemini_client import get_chat_model
from app.models.schemas import ValidationResult

SYSTEM_PROMPT = """You are a strict fact-checker. You will be given a draft \
reply and the context it was supposed to be based on. Identify any factual \
claim in the draft (clinic hours, policies, appointment details, medical \
facts) that is NOT directly supported by the context.

Set grounded=false if there is at least one unsupported claim, and list each\
one in unsupported_claims (short phrases, not full sentences). Set \
grounded=true only if every factual claim traces back to the context.\
General pleasantries ("happy to help", "let us know if you have questions")\
are not factual claims and don't count.
"""


def validate_response(draft_response: str, context_chunks: list[str]) -> ValidationResult:
    model = get_chat_model().with_structured_output(ValidationResult)

    context_block = "\n---\n".join(context_chunks) if context_chunks else "(no context was provided)"
    human_prompt = f"Draft reply:\n{draft_response}\n\nContext:\n{context_block}"

    return model.invoke([("system", SYSTEM_PROMPT), ("human", human_prompt)])
