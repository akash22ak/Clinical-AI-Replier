"""
The routing policy (FR-06) as a single pure function, deliberately kept out
of the LangGraph node code so it can be unit tested without spinning up the
graph, Mongo, or an LLM call.

Rule: route to HITL if risk isn't LOW, OR the model's own confidence in the
risk classification is below threshold, OR the grounding/validation check
found an unsupported claim. Any one of these is enough to require a human.
"""
from app.models.schemas import RiskLevel


def needs_hitl(
    risk: RiskLevel,
    risk_confidence: float,
    grounded: bool,
    min_confidence: float,
) -> bool:
    if risk != RiskLevel.LOW:
        return True
    if risk_confidence < min_confidence:
        return True
    if not grounded:
        return True
    return False
