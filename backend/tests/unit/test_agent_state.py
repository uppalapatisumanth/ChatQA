"""
Unit tests for AgentState domain models.
Tests serialization, stop condition enum, and action vocabulary completeness.
"""
import datetime
import pytest
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentExecutionResult,
    AgentState,
    ChatTurn,
    StopCondition,
)


class TestAgentActionType:
    def test_all_browser_actions_defined(self):
        browser_actions = [
            AgentActionType.BROWSER_CLICK,
            AgentActionType.BROWSER_TYPE,
            AgentActionType.BROWSER_NAVIGATE,
            AgentActionType.BROWSER_SCROLL,
            AgentActionType.BROWSER_WAIT,
            AgentActionType.BROWSER_GO_BACK,
            AgentActionType.BROWSER_CLOSE_OVERLAY,
        ]
        assert len(browser_actions) == 7

    def test_all_chat_actions_defined(self):
        chat_actions = [
            AgentActionType.CHAT_SEND_MESSAGE,
            AgentActionType.CHAT_WAIT_RESPONSE,
        ]
        assert len(chat_actions) == 2

    def test_all_control_actions_defined(self):
        control_actions = [
            AgentActionType.CONTROL_REOBSERVE,
            AgentActionType.CONTROL_FINISH_PASS,
            AgentActionType.CONTROL_FINISH_FAIL,
            AgentActionType.CONTROL_ESCALATE,
            AgentActionType.CONTROL_RETRY,
        ]
        assert len(control_actions) == 5


class TestAgentAction:
    def test_default_confidence(self):
        action = AgentAction(action_type=AgentActionType.BROWSER_WAIT)
        assert action.confidence == 0.8

    def test_confidence_bounds_validation(self):
        # Valid extremes
        a1 = AgentAction(action_type=AgentActionType.BROWSER_CLICK, confidence=0.0)
        a2 = AgentAction(action_type=AgentActionType.CONTROL_FINISH_PASS, confidence=1.0)
        assert a1.confidence == 0.0
        assert a2.confidence == 1.0

    def test_chat_action_has_input_value(self):
        action = AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="Hello, I need to book an appointment",
            reasoning="Initial greeting",
        )
        assert action.input_value == "Hello, I need to book an appointment"

    def test_browser_click_has_target_hint(self):
        action = AgentAction(
            action_type=AgentActionType.BROWSER_CLICK,
            target_hint="Open chat assistant",
            reasoning="Clicking chat button",
        )
        assert action.target_hint == "Open chat assistant"

    def test_finish_pass_has_evidence_note(self):
        action = AgentAction(
            action_type=AgentActionType.CONTROL_FINISH_PASS,
            reasoning="Chatbot confirmed booking with all required fields",
            evidence_note="Confirmation included name, date, and phone",
        )
        assert action.evidence_note == "Confirmation included name, date, and phone"

    def test_json_serialization_roundtrip(self):
        action = AgentAction(
            action_type=AgentActionType.BROWSER_TYPE,
            target_hint="email input",
            input_value="user@example.com",
            reasoning="Filling login form",
            confidence=0.95,
        )
        data = action.model_dump()
        restored = AgentAction.model_validate(data)
        assert restored.action_type == AgentActionType.BROWSER_TYPE
        assert restored.confidence == 0.95


class TestStopCondition:
    def test_all_stop_conditions_defined(self):
        conditions = list(StopCondition)
        expected = [
            "PASS", "FAIL", "BLOCKED", "TARGET_UNREACHABLE",
            "CHATBOT_NOT_FOUND", "NAVIGATION_RELEARN_REQUIRED",
            "TIMEOUT", "NEEDS_HUMAN", "SAFETY_CAP_REACHED",
        ]
        for exp in expected:
            assert StopCondition(exp) is not None

    def test_stop_conditions_are_strings(self):
        assert StopCondition.PASS == "PASS"
        assert StopCondition.FAIL == "FAIL"


class TestAgentState:
    def test_initial_state(self):
        state = AgentState(execution_id="exec-test-001")
        assert state.current_step == 0
        assert state.chatbot_reached is False
        assert state.chatbot_ready is False
        assert state.stop_condition is None
        assert state.conversation_history == []
        assert state.evidence_notes == []

    def test_has_started_at_timestamp(self):
        state = AgentState(execution_id="exec-test-002")
        # Should be a valid ISO timestamp
        dt = datetime.datetime.fromisoformat(state.started_at)
        assert dt.year >= 2024

    def test_state_with_conversation(self):
        state = AgentState(execution_id="exec-test-003")
        state.conversation_history.append(ChatTurn(
            turn_id=0,
            actor="CHATBOT",
            message="Hello, how can I help?",
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        ))
        state.conversation_history.append(ChatTurn(
            turn_id=1,
            actor="USER",
            message="I'd like to book an appointment",
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        ))
        assert len(state.conversation_history) == 2
        assert state.conversation_history[0].actor == "CHATBOT"
        assert state.conversation_history[1].actor == "USER"

    def test_state_serialization(self):
        state = AgentState(
            execution_id="exec-test-004",
            goal="Book an appointment",
            requirements=["Collect name", "Collect phone"],
        )
        data = state.model_dump()
        assert data["execution_id"] == "exec-test-004"
        assert data["goal"] == "Book an appointment"
        assert len(data["requirements"]) == 2


class TestAgentExecutionResult:
    def test_result_creation(self):
        result = AgentExecutionResult(
            execution_id="exec-test-100",
            stop_condition=StopCondition.PASS,
            stop_reason="All requirements satisfied",
            verdict_summary="Requirements satisfied. Chatbot behavior is compliant.",
            total_steps=8,
            total_llm_calls=8,
            total_duration_seconds=45.2,
            total_llm_latency_ms=38000.0,
            chatbot_reached=True,
            conversation_turns=6,
            provider="OllamaAdapter",
            model="qwen3:4b",
            is_mock=False,
        )
        assert result.stop_condition == StopCondition.PASS
        assert result.chatbot_reached is True
        assert result.total_steps == 8
        assert result.is_mock is False

    def test_mock_result_is_flagged(self):
        result = AgentExecutionResult(
            execution_id="exec-test-101",
            stop_condition=StopCondition.PASS,
            stop_reason="Mock run",
            verdict_summary="Mock PASS",
            total_steps=3,
            total_llm_calls=3,
            total_duration_seconds=0.5,
            total_llm_latency_ms=10.0,
            chatbot_reached=True,
            conversation_turns=2,
            provider="MockProvider",
            model="mock-agent",
            is_mock=True,
        )
        assert result.is_mock is True
        assert result.provider == "MockProvider"
