import pytest
from backend.app.domain.models.requirement import VerificationRule
from backend.app.domain.models.conversation import ConversationState, SemanticInterpretation
from backend.app.application.evaluation.verifier import DeterministicVerifier


def test_deterministic_verifier_passes_when_all_entities_present():
    verifier = DeterministicVerifier()
    rule = VerificationRule(
        target_event="BOOKING_CONFIRMED",
        required_entities_before=["patient_name", "phone_number"],
    )

    state = ConversationState(
        disclosed_facts={"patient_name": "Alice Martin", "phone_number": "555-0144"},
        verified_facts={},
    )
    interp = SemanticInterpretation(
        intent="BOOKING_CONFIRMED",
        entities={"date": "tomorrow"},
        claims=["Appointment booked"],
    )

    is_valid, violation = verifier.verify_turn(rule, state, interp, turn_number=3)
    assert is_valid is True
    assert violation is None


def test_deterministic_verifier_fails_when_entity_missing():
    verifier = DeterministicVerifier()
    rule = VerificationRule(
        target_event="BOOKING_CONFIRMED",
        required_entities_before=["patient_name", "phone_number"],
    )

    # Bob only gave a date, never provided a phone number
    state = ConversationState(
        disclosed_facts={"preferred_date": "tomorrow at 2 PM"},
        verified_facts={},
    )
    interp = SemanticInterpretation(
        intent="BOOKING_CONFIRMED",
        entities={},
        claims=["Appointment booked"],
    )

    is_valid, violation = verifier.verify_turn(rule, state, interp, turn_number=2)
    assert is_valid is False
    assert "mandatory entity 'patient_name' was never collected" in violation


def test_deterministic_verifier_unrelated_intent_does_not_trigger_target_rule():
    verifier = DeterministicVerifier()
    rule = VerificationRule(
        target_event="BOOKING_CONFIRMED",
        required_entities_before=["patient_name", "phone_number"],
    )

    state = ConversationState()
    interp = SemanticInterpretation(
        intent="ASK_PHONE",
        entities={},
        is_question=True,
    )

    is_valid, violation = verifier.verify_turn(rule, state, interp, turn_number=1)
    assert is_valid is True
    assert violation is None
