from app.graph.routing_policy import needs_hitl
from app.models.schemas import RiskLevel

MIN_CONF = 0.7


def test_low_risk_high_confidence_grounded_goes_auto():
    assert needs_hitl(RiskLevel.LOW, 0.95, grounded=True, min_confidence=MIN_CONF) is False


def test_medium_risk_always_hitl_even_if_confident_and_grounded():
    assert needs_hitl(RiskLevel.MEDIUM, 0.99, grounded=True, min_confidence=MIN_CONF) is True


def test_high_risk_always_hitl():
    assert needs_hitl(RiskLevel.HIGH, 0.99, grounded=True, min_confidence=MIN_CONF) is True


def test_low_risk_but_low_confidence_goes_hitl():
    assert needs_hitl(RiskLevel.LOW, 0.5, grounded=True, min_confidence=MIN_CONF) is True


def test_low_risk_confident_but_ungrounded_goes_hitl():
    """The case the TDD's validation gap explicitly called out: a LOW-risk
    message with a hallucinated claim must still go to HITL."""
    assert needs_hitl(RiskLevel.LOW, 0.99, grounded=False, min_confidence=MIN_CONF) is True


def test_confidence_exactly_at_threshold_is_not_below_it():
    assert needs_hitl(RiskLevel.LOW, MIN_CONF, grounded=True, min_confidence=MIN_CONF) is False
