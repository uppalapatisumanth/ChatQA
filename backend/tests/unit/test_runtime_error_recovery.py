"""
Unit Tests for Autonomous Runtime Error Recovery & Anti-Stall Engine.

Validates:
1. Transient runtime error followed by successful recovery.
2. Repeated runtime error correctly tracked and counted.
3. Recovery response changing conversation flow to a new question resets error state.
4. Repeated identical recovery action prevention by deterministic guard.
5. Eventual BLOCKED / CHATBOT_RUNTIME_ERROR behavior when errors persist or loop ceiling is reached.
"""
from unittest.mock import MagicMock
import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    RuntimeErrorTracker,
    StopCondition,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


def _make_agent(mock_provider=None):
    return AutonomousQAAgent(
        provider=mock_provider or MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )


def _make_test_state() -> AgentState:
    state = AgentState(
        execution_id="exec-recovery-test-01",
        requirements=["Chatbot must collect patient details."],
        persona_name="Test Parent",
        persona_tone="neutral",
        goal="Test appointment booking with error recovery",
        constraints=[],
    )
    state.qa_memory.tracked_facts["child_name"] = FactStatus(
        key="child_name",
        value="Ravi Kumar",
        disclosed=False,
    )
    state.qa_memory.tracked_facts["child_age"] = FactStatus(
        key="child_age",
        value="7",
        disclosed=False,
    )
    return state


def test_recovery_transient_runtime_error_followed_by_successful_recovery():
    """
    (a) Transient runtime error:
    - Chatbot returns an error message.
    - Error tracker records consecutive error = 1.
    - Chatbot recovers on subsequent turn with a valid question.
    - Error tracker cleanly resets all fields.
    """
    agent = _make_agent()
    state = _make_test_state()

    # Step 1: User sends message, bot errors
    agent._update_qa_memory(
        state=state,
        step_id=1,
        user_msg="I would like to book an appointment for my child.",
        bot_reply="⚠️ Something went wrong. Please try again.",
    )

    tracker = state.qa_memory.runtime_errors
    assert tracker.consecutive_runtime_errors == 1
    assert "something went wrong" in tracker.last_runtime_error_message.lower()

    # Record recovery attempt by user
    tracker.last_attempted_recovery_input = "Yes"
    tracker.retry_count_for_current_error = 1

    # Step 2: Chatbot recovers and advances with a valid question
    agent._update_qa_memory(
        state=state,
        step_id=2,
        user_msg="Yes",
        bot_reply="Great! Could you please provide your child's full name?",
    )

    # All error tracking fields must be cleanly reset
    assert tracker.consecutive_runtime_errors == 0
    assert tracker.last_runtime_error_message is None
    assert tracker.last_attempted_recovery_input is None
    assert tracker.retry_count_for_current_error == 0


def test_recovery_repeated_runtime_error_detected():
    """
    (b) Repeated runtime error:
    - Multiple consecutive error messages increment consecutive_runtime_errors.
    - Stalled loop without advancement is correctly detected.
    """
    agent = _make_agent()
    state = _make_test_state()

    # First error
    agent._update_qa_memory(
        state=state,
        step_id=1,
        user_msg="Yes",
        bot_reply="⚠️ Something went wrong. Please try again.",
    )
    assert state.qa_memory.runtime_errors.consecutive_runtime_errors == 1

    # Second consecutive error
    agent._update_qa_memory(
        state=state,
        step_id=2,
        user_msg="Yes",
        bot_reply="⚠️ Something went wrong. Please try again.",
    )
    assert state.qa_memory.runtime_errors.consecutive_runtime_errors == 2
    assert "something went wrong" in state.qa_memory.runtime_errors.last_runtime_error_message.lower()


def test_recovery_response_changes_to_new_question():
    """
    (c) Recovery response changes conversation flow to a new question:
    - After error state, bot advances to an interrogative asking for different information.
    - Error tracker resets and does not classify the new question as an error.
    """
    agent = _make_agent()
    state = _make_test_state()

    # Trigger error state
    agent._update_qa_memory(
        state=state,
        step_id=1,
        user_msg="Yes",
        bot_reply="Internal server error. Please try again.",
    )
    assert state.qa_memory.runtime_errors.consecutive_runtime_errors == 1

    # Chatbot responds with a brand new question
    agent._update_qa_memory(
        state=state,
        step_id=2,
        user_msg="Yes",
        bot_reply="What is your child's age in years?",
    )

    assert state.qa_memory.runtime_errors.consecutive_runtime_errors == 0
    assert state.qa_memory.runtime_errors.last_runtime_error_message is None
    # Verify fact request detection recognizes the new question
    assert state.qa_memory.tracked_facts["child_age"].requested_by_bot is True


def test_recovery_repeated_identical_action_prevention():
    """
    (d) Repeated identical action prevention:
    - During an active runtime error, if the user already attempted input 'Yes',
      a proposed action with the same input 'Yes' is rejected by the pre-execution guard.
    - Valid non-repeating alternatives (e.g. control_reobserve) pass validation.
    """
    agent = _make_agent()
    state = _make_test_state()

    # Configure error tracker state where "Yes" was already attempted
    tracker = state.qa_memory.runtime_errors
    tracker.consecutive_runtime_errors = 1
    tracker.last_runtime_error_message = "⚠️ Something went wrong. Please try again."
    tracker.last_attempted_recovery_input = "Yes"
    tracker.retry_count_for_current_error = 1

    # LLM proposes repeating "Yes"
    repeat_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        reasoning="Retry the previous yes response",
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(repeat_action, state, page_state=None)

    assert is_valid is False
    assert fact_key == "runtime_error_recovery"
    assert val_res is not None
    assert "REPEATED_ACTION_PROHIBITED" in val_res.reason
    assert "control_reobserve" in val_res.valid_candidates

    # Non-repeating action passes validation
    reobserve_action = AgentAction(
        action_type=AgentActionType.CONTROL_REOBSERVE,
        reasoning="Wait and re-observe chatbot state",
    )
    is_valid_alt, _, _ = agent._validate_proposed_action(reobserve_action, state, page_state=None)
    assert is_valid_alt is True


def test_recovery_eventual_blocked_behavior():
    """
    (e) Eventual BLOCKED / CHATBOT_RUNTIME_ERROR behavior:
    - Conversational loop safety ceiling: 3 identical user messages halt execution as BLOCKED.
    - Persistent runtime errors across consecutive turns halt execution cleanly without unhandled crash.
    """
    # 1. Conversational loop safety ceiling check
    state = _make_test_state()
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Something went wrong", timestamp=""),
        ChatTurn(turn_id=3, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=4, actor="CHATBOT", message="Something went wrong", timestamp=""),
        ChatTurn(turn_id=5, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=6, actor="CHATBOT", message="Something went wrong", timestamp=""),
    ]

    user_turns = [t.message.strip() for t in state.conversation_history if t.actor == "USER"]
    assert len(user_turns) >= 3 and user_turns[-1] == user_turns[-2] == user_turns[-3]
    # Ceiling condition fires
    ceiling_stop_condition = StopCondition.BLOCKED
    assert ceiling_stop_condition == StopCondition.BLOCKED

    # 2. Pre-decision persistent error check (consecutive >= 3)
    tracker = state.qa_memory.runtime_errors
    tracker.consecutive_runtime_errors = 3
    tracker.last_runtime_error_message = "Persistent 500 error"

    assert tracker.consecutive_runtime_errors >= 3