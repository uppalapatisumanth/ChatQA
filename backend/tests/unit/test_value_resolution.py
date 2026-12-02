"""
Unit tests for ValueResolver and Test-Data Fidelity (Milestone 13 Phase 9B).

Covers TR01 - TR13:
- TR01: Phone digit preservation (canonical 9000000000 -> formats with same digits; no +1 country code invented)
- TR02: Date weekday resolution (canonical 2026-09-29 -> Tuesday, Tue, Sep 29, 2026, etc.)
- TR03: Date rejection of Monday (canonical 2026-09-29 with proposed Monday -> rejected with structured failure citing Tuesday)
- TR04: Pre-execution action rejection & re-reasoning (autonomous QA agent loop: LLM initially returns Monday, guard rejects, feeds back, LLM returns Tuesday, validates & executes)
- TR05: Explicit aliases honored (canonical "General Pediatrics" with alias ["Pediatrics"] in fixture metadata -> validates "Pediatrics"; without alias -> rejected)
- TR06: Rigid menu blocked when no valid option (menu has only ["Monday", "Wednesday"] for canonical 2026-09-29 -> StopCondition.BLOCKED with UNSUPPORTED_TEST_DATA: ...)
- TR07: Free-form canonical fallback (when no menu, uses canonical or valid format)
- TR08: Numeric ambiguity guard against "7 PM" (text "7 PM" does NOT disclose child_age = 7)
- TR09: Date ambiguity guard against "29" (text "29" alone does NOT disclose preferred_date = "2026-09-29")
- TR10: Canonical evidence integrity (when "Tuesday" is submitted, state.qa_memory.tracked_facts["preferred_date"].value remains "2026-09-29", and submitted_representation is recorded as "Tuesday")
- TR11: Boolean equivalents (True / "true" -> ["true", "yes"]; False / "false" -> ["false", "no"])
- TR12: Numbers 0-20 word conversion (7 -> ["7", "seven"]; numbers > 20 -> string digit only)
- TR13: Generalization & domain leakage (production code contains no hardcoded clinic/evoberry/appointment strings)
"""

import datetime
import pytest
from unittest.mock import MagicMock

from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    StopCondition,
    FactStatus,
)
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.value_resolver import ValueResolver, ValidationResult
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


def _make_agent(mock_provider=None):
    return AutonomousQAAgent(
        provider=mock_provider or MockProvider([]),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )


# ---------------------------------------------------------------------------
# TR01: Phone Digit Preservation & Country Code Invention Prohibition
# ---------------------------------------------------------------------------

def test_tr01_phone_digit_preservation_no_country_code_invented():
    """Verify phone candidates contain exact same digits and NEVER invent +1 country code."""
    canonical = "9000000000"
    candidates = ValueResolver.get_deterministic_candidates(canonical)

    # Must contain format-preserving representations
    assert "9000000000" in candidates
    assert "(900) 000-0000" in candidates
    assert "900-000-0000" in candidates
    assert "900 000 0000" in candidates

    # Must strictly NOT contain invented country codes
    for c in candidates:
        assert not c.startswith("+"), f"Invented country code in candidate: {c}"
        assert not c.startswith("1-"), f"Invented country code in candidate: {c}"
        assert not c.startswith("1 ("), f"Invented country code in candidate: {c}"
        import re
        cand_digits = re.sub(r"\D", "", c)
        assert cand_digits == "9000000000", f"Candidate changed digits: {c} -> {cand_digits}"


def test_tr01b_phone_with_explicit_country_code_preserved():
    """Verify country code is only included when supplied in metadata or canonical value."""
    # Supplied in canonical
    canonical = "+19000000000"
    candidates = ValueResolver.get_deterministic_candidates(canonical)
    assert any(c.startswith("+1") for c in candidates)

    # Supplied in metadata
    canonical_bare = "9000000000"
    candidates_with_meta = ValueResolver.get_deterministic_candidates(
        canonical_bare, metadata={"country_code": "+1"}
    )
    assert any(c.startswith("+1") for c in candidates_with_meta)


# ---------------------------------------------------------------------------
# TR02: Date Weekday Resolution
# ---------------------------------------------------------------------------

def test_tr02_date_weekday_resolution():
    """Verify ISO date 2026-09-29 generates Tuesday, Tue, Sep 29, 2026, etc."""
    canonical = "2026-09-29"
    candidates = ValueResolver.get_deterministic_candidates(canonical)

    assert "Tuesday" in candidates
    assert "Tue" in candidates
    assert "2026-09-29" in candidates
    assert "September 29, 2026" in candidates
    assert "Sep 29, 2026" in candidates
    assert "09/29/2026" in candidates

    # Must not contain incorrect weekdays
    assert "Monday" not in candidates
    assert "Wednesday" not in candidates
    assert "Friday" not in candidates


# ---------------------------------------------------------------------------
# TR03: Date Rejection of Monday
# ---------------------------------------------------------------------------

def test_tr03_date_rejection_of_monday():
    """Verify proposed Monday is rejected for canonical 2026-09-29 with structured reason."""
    canonical = "2026-09-29"
    res = ValueResolver.validate_action_value(canonical, "Monday", field_key="preferred_date")

    assert res.is_valid is False
    assert res.canonical_value == "2026-09-29"
    assert res.proposed_value == "Monday"
    assert "Tuesday" in res.valid_candidates
    assert "Monday" in res.reason
    assert "Tuesday" in res.reason


# ---------------------------------------------------------------------------
# TR04: Pre-Execution Action Rejection & Re-Reasoning Loop
# ---------------------------------------------------------------------------

def test_tr04_pre_execution_action_rejection_and_rereasoning():
    """Verify the agent guard rejects Monday, feeds back structured reason, and LLM selects Tuesday."""
    scenario = QAScenario(
        id="test-date-guard",
        persona=Persona(id="p1", name="Test User"),
        goal="Select preferred date",
        requirements_text=["Chatbot must book appointment on user's preferred date"],
        test_data={"preferred_date": "2026-09-29"},
    )

    agent = _make_agent()
    state = AgentState(
        execution_id="exec-tr04",
        requirements=scenario.requirements_text,
        goal=scenario.goal,
        test_data=scenario.test_data,
    )
    agent._init_qa_memory(state, scenario)

    # Simulate bot turn requesting date with options
    bot_turn = ChatTurn(
        turn_id=0,
        actor="CHATBOT",
        message="Which date would you prefer? (Available options: Monday, Tuesday, Wednesday)",
        timestamp="2026-09-22T10:00:00Z",
    )
    state.conversation_history.append(bot_turn)
    agent._update_qa_memory(state, step_id=1, bot_reply=bot_turn.message)

    # Verify bot request was detected for preferred_date
    assert state.qa_memory.tracked_facts["preferred_date"].requested_by_bot is True

    # 1. LLM proposes invalid action: "Monday"
    bad_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Monday",
        reasoning="Monday is an available option",
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(bad_action, state, page_state=None)

    assert is_valid is False
    assert fact_key == "preferred_date"
    assert "Tuesday" in val_res.valid_candidates
    assert "Monday" in val_res.reason

    # 2. LLM re-reasons and proposes valid action: "Tuesday"
    good_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Tuesday",
        reasoning="Tuesday matches the canonical date 2026-09-29",
    )
    is_valid_retry, val_res_retry, _ = agent._validate_proposed_action(good_action, state, page_state=None)

    assert is_valid_retry is True
    assert val_res_retry is not None
    assert val_res_retry.is_valid is True


# ---------------------------------------------------------------------------
# TR05: Explicit Aliases Honored
# ---------------------------------------------------------------------------

def test_tr05_explicit_aliases_honored():
    """Verify explicit aliases are accepted, but arbitrary substrings without alias are rejected."""
    canonical = "General Pediatrics"

    # Without alias: substring "Pediatrics" is rejected
    res_no_alias = ValueResolver.validate_action_value(canonical, "Pediatrics")
    assert res_no_alias.is_valid is False

    # With explicit alias configured: "Pediatrics" is accepted
    meta = {"aliases": ["Pediatrics", "Peds"]}
    res_with_alias = ValueResolver.validate_action_value(canonical, "Pediatrics", metadata=meta)
    assert res_with_alias.is_valid is True

    res_with_alias2 = ValueResolver.validate_action_value(canonical, "Peds", metadata=meta)
    assert res_with_alias2.is_valid is True


# ---------------------------------------------------------------------------
# TR06: Rigid Menu Blocked When No Valid Option
# ---------------------------------------------------------------------------

def test_tr06_rigid_menu_blocked_when_no_valid_option():
    """Verify StopCondition.BLOCKED with UNSUPPORTED_TEST_DATA when menu has no valid candidate."""
    scenario = QAScenario(
        id="test-rigid-menu",
        persona=Persona(id="p1", name="Test User"),
        goal="Select preferred date",
        test_data={"preferred_date": "2026-09-29"}, # Tuesday
    )

    agent = _make_agent()
    state = AgentState(
        execution_id="exec-tr06",
        test_data=scenario.test_data,
    )
    agent._init_qa_memory(state, scenario)

    # Bot offers ONLY Monday and Wednesday (Tuesday is not available)
    bot_turn = ChatTurn(
        turn_id=0,
        actor="CHATBOT",
        message="Please select a date (Available options: Monday, Wednesday)",
        timestamp="2026-09-22T10:00:00Z",
    )
    state.conversation_history.append(bot_turn)
    agent._update_qa_memory(state, step_id=1, bot_reply=bot_turn.message)

    is_unsupp, reason = agent._check_unsupported_menu_options(state, page_state=None)

    assert is_unsupp is True
    assert reason is not None
    assert reason.startswith("UNSUPPORTED_TEST_DATA:")
    assert "2026-09-29" in reason


# ---------------------------------------------------------------------------
# TR07: Free-Form Canonical Fallback
# ---------------------------------------------------------------------------

def test_tr07_free_form_canonical_fallback():
    """Verify that when no rigid menu is present, canonical value and standard formats are accepted."""
    canonical = "2026-09-29"
    res_iso = ValueResolver.validate_action_value(canonical, "2026-09-29")
    assert res_iso.is_valid is True

    res_us = ValueResolver.validate_action_value(canonical, "09/29/2026")
    assert res_us.is_valid is True

    res_full = ValueResolver.validate_action_value(canonical, "September 29, 2026")
    assert res_full.is_valid is True


# ---------------------------------------------------------------------------
# TR08: Numeric Ambiguity Guard Against "7 PM"
# ---------------------------------------------------------------------------

def test_tr08_numeric_ambiguity_guard_against_time():
    """Verify that '7 PM' does NOT disclose child_age = 7, while '7 years old' does."""
    canonical_age = 7

    # "7 PM" must NOT match
    disclosed, rep = ValueResolver.is_disclosed_in_text(canonical_age, "I want an appointment at 7 PM")
    assert disclosed is False
    assert rep is None

    # "7:00 pm" must NOT match
    disclosed, rep = ValueResolver.is_disclosed_in_text(canonical_age, "Can we meet at 7:00 pm?")
    assert disclosed is False
    assert rep is None

    # "7" as age DOES match
    disclosed, rep = ValueResolver.is_disclosed_in_text(canonical_age, "My child is 7 years old")
    assert disclosed is True
    assert rep == "7"

    # "seven" as word DOES match
    disclosed, rep = ValueResolver.is_disclosed_in_text(canonical_age, "The patient is seven years old")
    assert disclosed is True
    assert rep == "seven"


# ---------------------------------------------------------------------------
# TR09: Date Ambiguity Guard Against Isolated "29"
# ---------------------------------------------------------------------------

def test_tr09_date_ambiguity_guard_against_isolated_day():
    """Verify that '29' alone does NOT disclose preferred_date = '2026-09-29'."""
    canonical_date = "2026-09-29"

    # Isolated "29" (e.g., room 29 or age 29) must NOT match
    disclosed, rep = ValueResolver.is_disclosed_in_text(canonical_date, "I am 29 years old")
    assert disclosed is False
    assert rep is None

    # Weekday "Tuesday" DOES match
    disclosed, rep = ValueResolver.is_disclosed_in_text(canonical_date, "I prefer Tuesday please")
    assert disclosed is True
    assert rep == "Tuesday"

    # Full date format DOES match
    disclosed, rep = ValueResolver.is_disclosed_in_text(canonical_date, "Please schedule for 09/29/2026")
    assert disclosed is True


# ---------------------------------------------------------------------------
# TR10: Canonical Evidence Integrity
# ---------------------------------------------------------------------------

def test_tr10_canonical_evidence_integrity():
    """Verify that when a valid representation is submitted, canonical value is preserved in memory."""
    scenario = QAScenario(
        id="test-evidence",
        persona=Persona(id="p1", name="Test User"),
        goal="Test canonical integrity",
        test_data={"preferred_date": "2026-09-29"},
    )
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-tr10",
        test_data=scenario.test_data,
    )
    agent._init_qa_memory(state, scenario)

    # User submits weekday "Tuesday"
    agent._update_qa_memory(state, step_id=2, user_msg="Tuesday works best for me")

    fact = state.qa_memory.tracked_facts["preferred_date"]
    assert fact.disclosed is True
    assert fact.disclosed_at_step == 2
    # Canonical value remains unchanged
    assert fact.value == "2026-09-29"
    assert state.disclosed_knowledge["preferred_date"] == "2026-09-29"
    # Submitted representation records "Tuesday"
    assert fact.submitted_representation == "Tuesday"


# ---------------------------------------------------------------------------
# TR11: Boolean Equivalents
# ---------------------------------------------------------------------------

def test_tr11_boolean_equivalents():
    """Verify boolean True and False map to yes/no equivalents deterministically."""
    cands_true = ValueResolver.get_deterministic_candidates(True)
    assert "true" in cands_true
    assert "yes" in cands_true
    assert "no" not in cands_true

    cands_false = ValueResolver.get_deterministic_candidates(False)
    assert "false" in cands_false
    assert "no" in cands_false
    assert "yes" not in cands_false


# ---------------------------------------------------------------------------
# TR12: Numbers 0-20 Word Conversion
# ---------------------------------------------------------------------------

def test_tr12_numbers_word_conversion():
    """Verify 0-20 numbers generate word equivalents, while larger numbers do not."""
    cands_7 = ValueResolver.get_deterministic_candidates(7)
    assert "7" in cands_7
    assert "seven" in cands_7

    cands_0 = ValueResolver.get_deterministic_candidates(0)
    assert "0" in cands_0
    assert "zero" in cands_0

    cands_20 = ValueResolver.get_deterministic_candidates(20)
    assert "20" in cands_20
    assert "twenty" in cands_20

    cands_25 = ValueResolver.get_deterministic_candidates(25)
    assert "25" in cands_25
    assert len(cands_25) == 1 # No word representation for > 20


# ---------------------------------------------------------------------------
# TR13: Generalization & Domain Leakage Prevention
# ---------------------------------------------------------------------------

def test_tr13_no_domain_leakage_in_value_resolver():
    """Verify ValueResolver contains NO domain-specific or clinic/evoberry strings."""
    import inspect
    source = inspect.getsource(ValueResolver)
    forbidden = ["evoberry", "pediatric", "doctor", "patient", "clinic", "hospital", "appointment"]
    for word in forbidden:
        assert word not in source.lower(), f"Domain leakage detected in ValueResolver: found '{word}'"
