"""Runs the real Presidio + spaCy model; skipped where they can't be loaded."""
import pytest

from app import deid


@pytest.fixture(scope="module", autouse=True)
def engines():
    try:
        import spacy

        if not spacy.util.is_package("en_core_web_lg"):
            pytest.skip("run: python -m spacy download en_core_web_lg")
        deid.deidentify("warm up")
    except ImportError as exc:
        pytest.skip(f"spaCy can't be loaded on this machine: {exc}")


def test_masks_personal_details():
    text = "I am John Doe, call me on 9876543210 or write to john@example.com"
    masked = deid.deidentify(text).anonymized
    for private in ("John Doe", "9876543210", "john@example.com"):
        assert private not in masked


@pytest.mark.parametrize("text", [
    "Can I come tomorrow at 10 am?",
    "Please move my appointment to 7 September at 2 PM",
    "I take 2 tablets of 500 mg twice a day",
])
def test_keeps_dates_times_and_doses(text):
    assert deid.deidentify(text).anonymized == text


def test_keeps_the_clinics_own_doctors_but_not_the_patient():
    text = "I am John Doe and I want to see dr rao tomorrow"
    start = text.index("dr rao")
    masked = deid.deidentify(text, keep=[(start, start + 6, "Dr. Kavya Rao (D003)")]).anonymized
    assert "Dr. Kavya Rao (D003)" in masked and "tomorrow" in masked and "John Doe" not in masked
