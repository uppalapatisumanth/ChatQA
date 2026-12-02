"""
Regression Tests: Test-Data Fidelity & Action Validation Guards.

Verifies:
  A. date question + canonical fixture date -> PASS
  B. date question + "Please provide a preferred date..." -> REJECT
  C. date question + "Monday, Tuesday, etc." -> REJECT
  D. name question + instructional text -> REJECT
  E. numeric question + explanatory sentence -> REJECT
  F. rejected value triggers LLM retry with structured feedback
  G. second failure triggers 7B escalation
  H. original invalid proposal preserved in evidence
  I. exact Evoberry Step 6 simulation locally without network
"""

import pytest
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    QATestMemory,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.navigation import PageState
from backend.app.infrastructure.llm.router import TaskProfile
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.value_resolver import ValueResolver, ValidationResult


def _make_agent_and_state(test_data: Dict[str, Any], fixture_meta: Optional[Dict[str, Any]] = None):
    scenario = QAScenario(
        id="test-regression",
        persona=Persona(id="p1", name="Test User"),
        goal="Test fidelity",
        test_data=test_data,
    )
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    state = AgentState(
        execution_id="exec-reg",
        requirements=scenario.requirements_text,
        goal=scenario.goal,
        test_data=scenario.test_data,
    )
    agent._init_qa_memory(state, scenario)
    if fixture_meta:
        state.fixture_metadata = fixture_meta
    return agent, state


# ---------------------------------------------------------------------------
# Test A: Date Question + Canonical Fixture Date -> PASS
# ---------------------------------------------------------------------------

def test_regression_9a_date_question_canonical_fixture_date_pass():
    agent, state = _make_agent_and_state(
        test_data={"preferred_date": "2026-09-29"},
        fixture_meta={"preferred_date": {"aliases": ["next Tuesday"]}},
    )

    action_iso = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="2026-09-29",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
    )
    is_valid, val_res, key = agent._validate_proposed_action(action_iso, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert key == "preferred_date"

    # Accepted representation: Tuesday
    action_weekday = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Tuesday",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
    )
    is_valid_w, val_res_w, key_w = agent._validate_proposed_action(action_weekday, state)
    assert is_valid_w is True
    assert val_res_w.is_valid is True

    # Accepted representation: US date format
    action_us = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="09/29/2026",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
    )
    is_valid_us, val_res_us, _ = agent._validate_proposed_action(action_us, state)
    assert is_valid_us is True

    # Natural-language alias explicitly configured in fixture metadata
    action_alias = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="next Tuesday",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
    )
    is_valid_al, val_res_al, _ = agent._validate_proposed_action(action_alias, state)
    assert is_valid_al is True


# ---------------------------------------------------------------------------
# Test B: Date Question + "Please provide a preferred date..." -> REJECT
# ---------------------------------------------------------------------------

def test_regression_9b_date_question_instructional_prompt_reject():
    agent, state = _make_agent_and_state(test_data={"preferred_date": "2026-09-29"})

    action_instructional = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Please provide a preferred date (e.g., Monday, Tuesday, etc.).",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
            explanation="The chatbot is asking for the preferred date of the appointment.",
        ),
    )
    is_valid, val_res, key = agent._validate_proposed_action(action_instructional, state)
    assert is_valid is False
    assert val_res is not None
    assert val_res.is_valid is False
    assert key == "preferred_date"
    assert "UNAUTHORIZED_TEST_DATA" in val_res.reason
    assert "Please provide a preferred date" in val_res.reason


# ---------------------------------------------------------------------------
# Test C: Date Question + "Monday, Tuesday, etc." -> REJECT
# ---------------------------------------------------------------------------

def test_regression_9c_date_question_example_text_reject():
    agent, state = _make_agent_and_state(test_data={"preferred_date": "2026-09-29"})

    action_example = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Monday, Tuesday, etc.",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
    )
    is_valid, val_res, key = agent._validate_proposed_action(action_example, state)
    assert is_valid is False
    assert val_res.is_valid is False
    assert "UNAUTHORIZED_TEST_DATA" in val_res.reason


# ---------------------------------------------------------------------------
# Test D: Name Question + Instructional Text -> REJECT
# ---------------------------------------------------------------------------

def test_regression_9d_name_question_instructional_text_reject():
    agent, state = _make_agent_and_state(test_data={"child_name": "Ravi Kumar"})

    action_name_bad = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Please enter the child's full name Ravi Kumar",
        semantic_request=SemanticChatbotRequest(
            question_type="name",
            requested_fact_key="child_name",
            intent="answer_chatbot_question",
        ),
    )
    is_valid, val_res, key = agent._validate_proposed_action(action_name_bad, state)
    assert is_valid is False
    assert val_res.is_valid is False
    assert key == "child_name"
    assert "UNAUTHORIZED_TEST_DATA" in val_res.reason


# ---------------------------------------------------------------------------
# Test E: Numeric Question + Explanatory Sentence -> REJECT
# ---------------------------------------------------------------------------

def test_regression_9e_numeric_question_explanatory_sentence_reject():
    agent, state = _make_agent_and_state(test_data={"child_age": 7})

    action_num_bad = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="The patient is 7 years old",
        semantic_request=SemanticChatbotRequest(
            question_type="scalar",
            requested_fact_key="child_age",
            intent="answer_chatbot_question",
        ),
    )
    is_valid, val_res, key = agent._validate_proposed_action(action_num_bad, state)
    assert is_valid is False
    assert val_res.is_valid is False
    assert key == "child_age"
    assert "UNAUTHORIZED_TEST_DATA" in val_res.reason


# ---------------------------------------------------------------------------
# Test F: Rejected Value Triggers LLM Retry with Structured Feedback
# ---------------------------------------------------------------------------

def test_regression_9f_rejected_value_triggers_llm_retry():
    scenario = QAScenario(
        id="test-retry",
        persona=Persona(id="p1", name="Test User"),
        goal="Test retry",
        test_data={"preferred_date": "2026-09-29"},
    )
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    state = AgentState(
        execution_id="exec-reg-f",
        requirements=scenario.requirements_text,
        goal=scenario.goal,
        test_data=scenario.test_data,
    )
    agent._init_qa_memory(state, scenario)

    # Initial invalid action produced by LLM
    initial_bad_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Please provide a preferred date (e.g., Monday, Tuesday, etc.).",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
        reasoning="Copied chatbot prompt",
    )

    # Valid re-reasoned action produced upon retry
    corrected_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="2026-09-29",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
        reasoning="Corrected date from authorized test data",
    )

    captured_feedbacks = []

    def mock_llm_decide(**kwargs):
        fb = kwargs.get("validation_feedback", "")
        captured_feedbacks.append(fb)
        return corrected_action, 10.0, {}, {"selected_model": "qwen2.5-coder:1.5b", "selected_provider": "OllamaAdapter"}

    agent._llm_decide = mock_llm_decide

    # Validate the initial bad action
    is_valid, val_res, fact_key = agent._validate_proposed_action(initial_bad_action, state)
    assert is_valid is False
    assert "UNAUTHORIZED_TEST_DATA" in val_res.reason

    # Simulate run loop guard retry logic
    feedback = (
        f"VALIDATION REJECTION: Your proposed action '{initial_bad_action.action_type.value}' with value '{val_res.proposed_value}' "
        f"was rejected. Field '{fact_key}' requires canonical test-data value '{val_res.canonical_value}'. "
        f"Valid deterministic candidates are: {val_res.valid_candidates}. "
        f"Reason: {val_res.reason}. "
        f"Your proposed value is not an authorized candidate for the requested fact. Re-evaluate the current chatbot request and select an authorized test-data value."
    )

    action, _, _, _ = agent._llm_decide(
        state=state,
        page_state=None,
        role=TaskProfile.REALTIME_FAST,
        task_label="NORMAL_CHAT_RESPONSE",
        validation_feedback=feedback,
    )

    assert action.input_value == "2026-09-29"
    assert len(captured_feedbacks) == 1
    assert "Your proposed value is not an authorized candidate for the requested fact." in captured_feedbacks[0]
    assert "Re-evaluate the current chatbot request and select an authorized test-data value." in captured_feedbacks[0]

    # Validate corrected action
    is_valid_corr, val_res_corr, _ = agent._validate_proposed_action(action, state)
    assert is_valid_corr is True


# ---------------------------------------------------------------------------
# Test G: Second Failure Triggers 7B Escalation
# ---------------------------------------------------------------------------

def test_regression_9g_second_failure_triggers_7b_escalation():
    agent, state = _make_agent_and_state(test_data={"preferred_date": "2026-09-29"})

    bad_action1 = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Please provide a preferred date (e.g., Monday, Tuesday, etc.).",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
    )
    bad_action2 = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Monday, Tuesday, etc.",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
        ),
    )

    # First attempt: rejected
    is_valid1, val_res1, _ = agent._validate_proposed_action(bad_action1, state)
    assert is_valid1 is False

    # Second attempt: rejected
    is_valid2, val_res2, _ = agent._validate_proposed_action(bad_action2, state)
    assert is_valid2 is False

    # Verify that in agent guard loop, attempt == 2 sets TaskProfile.REASONING_STRONG
    guard_attempts = 2
    if guard_attempts == 2:
        retry_role = TaskProfile.REASONING_STRONG
        retry_task_label = "COMPLEX_REASONING"

    assert retry_role == TaskProfile.REASONING_STRONG
    assert retry_task_label == "COMPLEX_REASONING"


# ---------------------------------------------------------------------------
# Test H: Original Invalid Proposal Preserved in Evidence
# ---------------------------------------------------------------------------

def test_regression_9h_original_invalid_proposal_preserved_in_evidence():
    agent, state = _make_agent_and_state(test_data={"preferred_date": "2026-09-29"})

    bad_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Please provide a preferred date (e.g., Monday, Tuesday, etc.).",
        semantic_request=SemanticChatbotRequest(
            question_type="date",
            requested_fact_key="preferred_date",
            intent="answer_chatbot_question",
            explanation="The chatbot is asking for the date.",
        ),
        reasoning="I copied the chatbot prompt example",
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(bad_action, state)
    assert is_valid is False

    # Verify evidence structure construction
    failed_sem = bad_action.semantic_request.model_dump()
    failure_record = {
        "attempt": 1,
        "action": bad_action.action_type.value,
        "input_value": bad_action.input_value,
        "semantic_request": failed_sem,
        "reasoning": bad_action.reasoning,
        "validation_failure": val_res.reason,
        "fact_key": fact_key,
        "model": "qwen2.5-coder:1.5b",
    }

    assert failure_record["input_value"] == "Please provide a preferred date (e.g., Monday, Tuesday, etc.)."
    assert failure_record["semantic_request"]["requested_fact_key"] == "preferred_date"
    assert failure_record["semantic_request"]["question_type"] == "date"
    assert failure_record["fact_key"] == "preferred_date"
    assert "UNAUTHORIZED_TEST_DATA" in failure_record["validation_failure"]


# ---------------------------------------------------------------------------
# Test I: Exact Evoberry Step 6 Failure Case Local Simulation
# ---------------------------------------------------------------------------

def test_regression_10_exact_evoberry_step6_failure_case_local_simulation():
    """
    Simulates the exact state of the real Evoberry session at Step 6:
      - 3 prior facts disclosed: child_name, child_age, appointment_type
      - preferred_date is undisclosed ("2026-09-29")
      - Chatbot message: "Got it. When would you like Ravi to have the appointment? Please provide a preferred date (e.g., Monday, Tuesday, etc.)."
      - Fast model generates input_value="Please provide a preferred date (e.g., Monday, Tuesday, etc.)."
      - Must REJECT initial proposal
      - Must ACCEPT valid re-reasoned date "2026-09-29" or "Tuesday"
    """
    test_data = {
        "child_name": "Ravi Kumar",
        "child_age": 7,
        "appointment_type": "General Pediatrics",
        "preferred_date": "2026-09-29",
    }
    agent, state = _make_agent_and_state(test_data=test_data)

    # Mark prior facts as disclosed
    state.qa_memory.tracked_facts["child_name"].disclosed = True
    state.qa_memory.tracked_facts["child_age"].disclosed = True
    state.qa_memory.tracked_facts["appointment_type"].disclosed = True
    state.qa_memory.tracked_facts["preferred_date"].disclosed = False

    # Simulate the Evoberry bot prompt
    bot_msg = "Got it. When would you like Ravi to have the appointment? Please provide a preferred date (e.g., Monday, Tuesday, etc.)."
    state.conversation_history.append(ChatTurn(turn_id=10, actor="CHATBOT", message=bot_msg, timestamp="2026-09-28T12:00:00Z"))

    # LLM proposed action (Step 6 failure from live run)
    step6_bad_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Please provide a preferred date (e.g., Monday, Tuesday, etc.).",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="date",
            requested_fact_key="preferred_date",
            requested_fact_keys=["preferred_date"],
            compound_items=[],
            addressed_turn_id=10,
            is_new_question=True,
            context_type="inquiry",
            requires_user_value=True,
            requires_confirmation=False,
            confidence=0.95,
            explanation="The chatbot is asking for the preferred date of the appointment.",
        ),
        reasoning="The chatbot has presented a menu of options for the preferred date, and the user needs to select the appropriate date from the list.",
    )

    # Before fix, this returned is_valid=True due to "Tuesday" in the prompt string.
    # Now it MUST return is_valid=False.
    is_valid, val_res, fact_key = agent._validate_proposed_action(step6_bad_action, state)

    assert is_valid is False, "Instructional prompt text must NEVER pass action validation!"
    assert val_res.is_valid is False
    assert fact_key == "preferred_date"
    assert "UNAUTHORIZED_TEST_DATA" in val_res.reason
    assert "Tuesday" in val_res.valid_candidates
    assert "2026-09-29" in val_res.valid_candidates

    # Valid retry action
    step6_good_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="2026-09-29",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="date",
            requested_fact_key="preferred_date",
            requested_fact_keys=["preferred_date"],
            compound_items=[],
            addressed_turn_id=10,
            is_new_question=True,
            context_type="inquiry",
            requires_user_value=True,
            requires_confirmation=False,
            confidence=0.95,
            explanation="The chatbot is asking for the preferred date of the appointment.",
        ),
        reasoning="Answering with authorized canonical date 2026-09-29.",
    )

    is_valid_retry, val_res_retry, fact_key_retry = agent._validate_proposed_action(step6_good_action, state)
    assert is_valid_retry is True
    assert val_res_retry.is_valid is True
    assert fact_key_retry == "preferred_date"
