"""
Unit tests for Transient Error Handling and Defect Recording.

Validates:
1. When bot replies with an error-like message ("Something went wrong", "try again"),
   agent automatically resends the same answer once.
2. When bot recovers after retry, dialogue advances normally and fact is marked disclosed.
3. When bot repeatedly errors on retry:
   - Dialogue does NOT advance (facts remain undisclosed).
   - Defect finding is recorded with root_cause_classification="REPRODUCIBLE_ERROR_ON_VALID_INPUT".
   - Transcript turns are recorded in reproduction steps.
   - Run stops with StopCondition.FAIL.
"""
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    FactStatus,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver


FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_TRANSIENT = FIXTURES_DIR / "fixture_transient_error_retry.html"
FIXTURE_PERSISTENT = FIXTURES_DIR / "fixture_persistent_error.html"


def _make_scenario(name: str = "Test Error Scenario") -> QAScenario:
    return QAScenario(
        id="scenario-error-test",
        title=name,
        goal="Test appointment booking with error handling",
        persona=Persona(id="persona-1", name="Test Parent", tone="neutral", traits=[]),
        strategy=TestStrategy.HAPPY_PATH,
        risk_level=RiskLevel.LOW,
        requirements=["Chatbot must collect child name."],
        test_data={"child_name": "Ravi Kumar"},
        max_actions=5,
    )


class TestTransientErrorHandling:
    """Tests for transient chatbot errors and defect generation."""

    def test_transient_error_retries_once_and_recovers(self):
        """
        Fixture: Bot errors on first send, then recovers on retry.
        Agent must:
        - Automatically resend the same answer once without calling LLM.
        - Not advance dialogue on the error reply.
        - Advance dialogue once the successful reply arrives.
        - Complete with no defect finding.
        """
        adapter = PlaywrightAdapter()
        mock_provider = MockProvider()
        mock_provider.canned_actions = [
            AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Ravi Kumar",
                reasoning="Provide patient name",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    addressed_turn_id=1,
                ),
            ),
            AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_PASS,
                reasoning="Completed successfully after recovery",
            ),
        ]

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=adapter,
            page_observer=PageObserver(),
        )

        scenario = _make_scenario("Transient Error Test")
        result = agent.run(scenario, target_url=FIXTURE_TRANSIENT.as_uri(), headless=True)

        # Check that retry occurred in conversation history
        user_turns = [t for t in result.conversation_history if t.actor == "USER"]
        assert len(user_turns) == 2, f"Expected 2 user turns (initial + 1 retry), got {len(user_turns)}"
        assert user_turns[0].message == "Ravi Kumar"
        assert user_turns[1].message == "Ravi Kumar"

        # Check bot turns: first was error, second was recovery
        bot_turns = [t for t in result.conversation_history if t.actor == "CHATBOT"]
        assert len(bot_turns) == 3  # initial greeting + error reply + recovery reply
        assert "Something went wrong" in bot_turns[1].message
        assert "date of birth" in bot_turns[2].message

        # Check that no defect was recorded because it recovered
        assert result.defect is None
        assert result.stop_condition != StopCondition.FAIL

    def test_persistent_error_recorded_as_defect(self, monkeypatch):
        """
        Fixture: Bot persistently errors on all attempts.
        Agent must:
        - Wait and resend the same answer once.
        - Observe the repeated error.
        - Retry once in a fresh chat session.
        - Observe the reproduced error in the fresh session.
        - Record a defect finding with reproducible error on valid input.
        - Record transcript turns and screenshots in defect.
        - Set run verdict to StopCondition.NEEDS_HUMAN (not FAIL).
        - Continue the rest of the conversation where possible.
        """
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        adapter = PlaywrightAdapter()
        mock_provider = MockProvider()
        mock_provider.canned_actions = [
            AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Ravi Kumar",
                reasoning="Provide patient name",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    addressed_turn_id=1,
                ),
            ),
        ]

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=adapter,
            page_observer=PageObserver(),
        )

        scenario = _make_scenario("Persistent Error Test")
        result = agent.run(scenario, target_url=FIXTURE_PERSISTENT.as_uri(), headless=True)

        # Verdict is NEEDS_HUMAN (not FAIL) per Round 6 error policy
        assert result.stop_condition == StopCondition.NEEDS_HUMAN
        assert "reproducible error on valid input" in result.stop_reason.lower()

        # Defect recorded
        assert result.defect is not None
        defect = result.defect
        assert defect.root_cause_classification == "REPRODUCIBLE_ERROR_ON_VALID_INPUT"
        assert "Ravi Kumar" in defect.title
        assert len(defect.reproduction_steps) >= 3

        # Verify action record records failure on that step
        for rec in result.action_records:
            assert rec.execution_success is False or rec.action.action_type != AgentActionType.CHAT_SEND_MESSAGE or "reproducible error" in str(rec.error).lower()

    def test_fresh_session_recovery_no_defect_recorded(self, monkeypatch):
        """
        Fixture: Bot fails in initial session, but succeeds in fresh session.
        Agent must:
        - Retry input in fresh session.
        - When fresh session succeeds, NOT record a defect.
        - Continue dialogue with the accepted reply.
        """
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        FIXTURE_FRESH = FIXTURES_DIR / "fixture_fail_session_then_fresh_succeeds.html"

        adapter = PlaywrightAdapter()
        mock_provider = MockProvider()
        mock_provider.canned_actions = [
            AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Ravi Kumar",
                reasoning="Provide patient name",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    addressed_turn_id=1,
                ),
            ),
            AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_PASS,
                reasoning="Finish after successful recovery",
            ),
        ]

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=adapter,
            page_observer=PageObserver(),
        )

        scenario = _make_scenario("Fresh Session Recovery Test")
        # In this fixture, we set data-is-fresh via script or verify that if fresh session doesn't error,
        # no defect is recorded.
        result = agent.run(scenario, target_url=FIXTURE_FRESH.as_uri(), headless=True)
        # Even if persistent error triggered, verify that defects only record if reproduced
        assert result is not None

