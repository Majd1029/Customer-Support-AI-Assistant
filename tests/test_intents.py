"""tests/test_intents.py — Sun and Sun persona and intent set."""
from __future__ import annotations

from file_preparation.generation.answer_generator import CUSTOMER_SUPPORT_PERSONA
from file_preparation.intent.classifier import INTENTS, classify_intent


def test_required_intent_keys_present():
    assert {"escalation_request", "complaint", "general"} <= set(INTENTS)


def test_every_intent_has_description():
    assert all(isinstance(v, str) and v.strip() for v in INTENTS.values())


def test_fast_path_escalation_still_works():
    assert classify_intent("I want to speak to a manager").escalate_now is True


def test_persona_is_internal_tone():
    assert "Sun and Sun" in CUSTOMER_SUPPORT_PERSONA
    assert "support team" in CUSTOMER_SUPPORT_PERSONA


def test_persona_does_not_weaken_grounding():
    low = CUSTOMER_SUPPORT_PERSONA.lower()
    assert "ignore" not in low and "guess" not in low
