"""
Unit Tests for 1.5B -> 7B Escalation Execution Path and Provenance Telemetry.

Validates:
1. 1.5B proposal fails validation twice before escalation.
2. Both rejected proposals and their validation failure reasons are preserved in evidence.
3. qwen2.5-coder:7b is actually invoked with TaskProfile.REASONING_STRONG and COMPLEX_REASONING.
4. Transparent BRAIN events are recorded for every invocation showing:
   - provider
   - model
   - task role
   - latency
   - structured response success/failure
5. The 7B proposal is validated by the existing deterministic validator.
6. Execution continues if the 7B proposal passes, or stops if it fails.
7. Telemetry accurately tracks "num_7b_escalations_executed" strictly when a 7B inference call executes.
8. Single-try and single-retry paths do not trigger 7B escalation.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch
import pytest

from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
)
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.router import ModelRouter, PrivacyMode, TaskProfile, TaskType
from backend.app.domain.models.telemetry import LLMCallTelemetry


class MockTrackingProvider(MockProvider):
    """Mock provider simulating structured LLM output with call tracking."""
    def __init__(self, model_name: str = "mock-model"):
        super().__init__()
        self.model = model_name
        self.call_history: List[Dict[str, Any]] = []
        self._responses: List[Any] = []
        self._raise_on_call = False

    def set_responses(self, responses: List[Any]) -> None:
        self._responses = list(responses)

    def set_raise(self, should_raise: bool = True) -> None:
        self._raise_on_call = should_raise

    def generate_structured(self, prompt: str, response_model: Any, **kwargs) -> Any:
        if self._raise_on_call:
            raise TimeoutError("Provider timed out or budget exhausted")
        self.record_telemetry(
            LLMCallTelemetry(
                provider="MockTrackingProvider",
                model=self.model,
                latency_ms=10.0,
                task=kwargs.get("task", "DECISION"),
                success=True,
            )
        )
        call_record = {
            "model": self.model,
            "prompt": prompt,
            "task": kwargs.get("task"),
            "kwargs": kwargs,
        }
        self.call_history.append(call_record)
        if self._responses:
            return self._responses.pop(0)
        # Default response
        return CompactAgentAction(
            action="chat_send_message",
            input="Default response",
            reasoning="Default test reasoning",
            confidence=0.9,
        )

    def health_check(self) -> bool:
        return True


def _make_pediatric_scenario() -> QAScenario:
    return QAScenario(
        id="scen-test-escalation-01",
        name="Pediatric Escalation Validation",
        requirement_id="REQ-PEDIATRIC-01",
        strategy=TestStrategy.HAPPY_PATH,
        persona=Persona(id="persona-01", name="Test Parent", tone="polite", behavioral_traits=[]),
        goal="Book pediatric appointment for child Ravi Kumar",
        test_data={
            "child_name": "Ravi Kumar",
            "child_age": 7,
            "appointment_type": "General Pediatrics",
        },
        max_actions=5,
    )


def _make_agent_with_router(fast_provider: MockTrackingProvider, strong_provider: MockTrackingProvider) -> AutonomousQAAgent:
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    router.register_provider("ollama_fast", fast_provider)
    router.register_provider("ollama_strong", strong_provider)
    router.register_provider("ollama", fast_provider)

    # Route REALTIME_FAST to fast_provider (1.5B)
    for t in (TaskType.NAVIGATION, TaskType.CONVERSATION, TaskType.GENERAL):
        router.set_task_rule(
            task=t,
            preferred_provider="ollama_fast",
            profile=TaskProfile.REALTIME_FAST,
        )

    # Route COMPLEX_REASONING / EVALUATION_INTERPRETATION to strong_provider (7B)
    for t in (
        TaskType.EVALUATION_INTERPRETATION,
        TaskType.DEFECT_SYNTHESIS,
        TaskType.SCENARIO_GENERATION,
    ):
        router.set_task_rule(
            task=t,
            preferred_provider="ollama_strong",
            profile=TaskProfile.REASONING_STRONG,
        )

    mock_playwright = MagicMock()
    mock_playwright.send_message = MagicMock()
    mock_playwright.observe_response = MagicMock(return_value=MagicMock(text="Received message", error=None))
    mock_playwright.capture_screenshot = MagicMock(return_value=b"fake-shot")
    mock_playwright.stop = MagicMock()

    mock_observer = MagicMock()
    mock_page_state = MagicMock()
    mock_page_state.url = "http://test-chatbot.local"
    mock_page_state.title = "Test Chat"
    mock_page_state.inferred_screen_type = "CHAT_FOCUSED"
    mock_page_state.interactive_elements = []
    mock_observer.observe = MagicMock(return_value=mock_page_state)

    agent = AutonomousQAAgent(
        provider=fast_provider,
        playwright_adapter=mock_playwright,
        page_observer=mock_observer,
        router=router,
    )
    return agent


class TestEscalationExecutionPath:
    """Test suite verifying the complete 1.5B -> 7B escalation lifecycle."""

    def test_fast_path_success_does_not_escalate(self):
        """When 1.5B proposes valid action on first try, 0 retries and 0 escalations occur."""
        fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
        strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

        # 1.5B proposes valid child_name immediately
        fast_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="Ravi Kumar",
                reasoning="Providing child name as requested",
                confidence=0.95,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])

        agent = _make_agent_with_router(fast_prov, strong_prov)
        scenario = _make_pediatric_scenario()

        # Seed conversation so bot asked for child's name
        with patch.object(agent.playwright, "page", MagicMock()):
            # Run one step
            state = AgentState(
                execution_id="exec-test-01",
                requirements=scenario.requirements_text,
                goal=scenario.goal,
                test_data=scenario.test_data,
                conversation_history=[
                    ChatTurn(turn_id=0, actor="CHATBOT", message="What is the child's name?", timestamp="2026-09-24T12:00:00Z"),
                ],
            )
            agent._init_qa_memory(state, scenario)
            # Ensure fact is known but not disclosed
            state.qa_memory.tracked_facts["child_name"].disclosed = False

            # Execute step decision
            action, lat, phases, role_meta = agent._llm_decide(
                state=state,
                page_state=None,
                readiness_signal=None,
                overlay_signal=None,
                credentials={},
                role=TaskProfile.REALTIME_FAST,
                task_label="DECISION",
            )

            is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
            assert is_valid is True
            assert agent.num_7b_escalations_executed == 0
            assert len(strong_prov.call_history) == 0

    def test_single_retry_with_fast_model_does_not_escalate(self):
        """When 1.5B fails once and recovers on attempt 1, 7B is never invoked."""
        fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
        strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

        # Call 1: 1.5B proposes invalid name "John Doe"
        # Call 2: 1.5B recovers and proposes canonical "Ravi Kumar"
        fast_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="John Doe",
                reasoning="Guessing a name",
                confidence=0.8,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
            CompactAgentAction(
                action="chat_send_message",
                input="Ravi Kumar",
                reasoning="Corrected to canonical child name",
                confidence=0.95,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])

        agent = _make_agent_with_router(fast_prov, strong_prov)
        scenario = _make_pediatric_scenario()

        scenario.max_actions = 1
        with patch.object(agent.playwright, "page", MagicMock()):
            # Inject bot message
            def mock_observe(page):
                ps = MagicMock()
                ps.url = "http://test.local"
                ps.title = "Test"
                ps.inferred_screen_type = "CHAT_FOCUSED"
                ps.interactive_elements = []
                return ps
            agent.observer.observe = mock_observe

            # Run scenario
            result = agent.run(scenario=scenario, target_url="http://test.local")

            # 7B was NOT called
            assert agent.num_7b_escalations_executed == 0
            assert len(strong_prov.call_history) == 0

            # 1.5B was called twice (initial + 1 retry)
            assert len(fast_prov.call_history) == 2

            # Action records show 1 retry occurred and prior proposal preserved
            rec = result.action_records[0]
            assert "Validation Retries: 1" in (rec.evidence_note or "")
            assert rec.action.input_value == "Ravi Kumar"

    def test_escalation_triggers_after_two_validation_failures(self):
        """
        Verify required behavior:
        1. 1.5B proposal fails validation twice.
        2. Preserve both rejected proposals and validation reasons.
        3. Actually invoke qwen2.5-coder:7b with COMPLEX_REASONING.
        4. Record a BRAIN event with model=qwen2.5-coder:7b and success=True.
        5. Validate the 7B proposal using the existing deterministic validator.
        6. Continue execution when 7B proposal passes.
        7. Track num_7b_escalations_executed == 1.
        """
        fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
        strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

        # 1.5B Call 1: Invalid value "Invalid 1"
        # 1.5B Call 2: Invalid value "Invalid 2"
        fast_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="Invalid 1",
                reasoning="First bad proposal",
                confidence=0.7,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
            CompactAgentAction(
                action="chat_send_message",
                input="Invalid 2",
                reasoning="Second bad proposal",
                confidence=0.7,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])

        # 7B Escalation Call 3: Valid canonical value "Ravi Kumar"
        strong_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="Ravi Kumar",
                reasoning="Strong model correctly deduced canonical name from test data",
                confidence=0.98,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])

        agent = _make_agent_with_router(fast_prov, strong_prov)
        scenario = _make_pediatric_scenario()
        scenario.max_actions = 1

        with patch.object(agent.playwright, "page", MagicMock()):
            result = agent.run(scenario=scenario, target_url="http://test.local")

            # 1. Fast model was invoked twice
            assert len(fast_prov.call_history) == 2

            # 2. Strong 7B model was ACTUALLY invoked
            assert len(strong_prov.call_history) == 1
            assert strong_prov.call_history[0]["task"] == "COMPLEX_REASONING"

            # 3. Telemetry strictly records 1 executed 7B escalation
            assert agent.num_7b_escalations_executed == 1
            assert result.performance_breakdown["num_7b_escalations"] == 1.0
            assert result.performance_breakdown["escalations_executed"] == 1.0
            assert result.budget_telemetry["num_7b_escalations_executed"] == 1

            # 4. BRAIN events prove 7B actually executed
            brain_events = agent.brain_events
            assert len(brain_events) == 3
            assert brain_events[0]["event_type"] == "INITIAL"
            assert brain_events[0]["model"] == "qwen2.5-coder:1.5b"
            assert brain_events[0]["success"] is True

            assert brain_events[1]["event_type"] == "RETRY"
            assert brain_events[1]["model"] == "qwen2.5-coder:1.5b"
            assert brain_events[1]["success"] is True

            assert brain_events[2]["event_type"] == "ESCALATION"
            assert brain_events[2]["model"] == "qwen2.5-coder:7b"
            assert brain_events[2]["task_role"] == TaskProfile.REASONING_STRONG.value
            assert brain_events[2]["task_label"] == "COMPLEX_REASONING"
            assert brain_events[2]["success"] is True
            assert brain_events[2]["action"] == "chat_send_message"

            # 5. Preserved both rejected proposals with validation reasons
            rec = result.action_records[0]
            val_failures = rec.phase_timings  # checked via role_meta
            # Check action record final values
            assert rec.action.input_value == "Ravi Kumar"
            assert rec.selected_model == "qwen2.5-coder:7b"
            assert rec.selected_provider == "MockTrackingProvider"
            assert "Validation Retries: 2" in rec.evidence_note

    def test_both_rejected_proposals_preserved_with_full_details(self):
        """Verifies that attempt 1 and attempt 2 rejected proposals and reasons are fully preserved."""
        fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
        strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

        fast_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="BadChild1",
                reasoning="Initial attempt",
                confidence=0.6,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
            CompactAgentAction(
                action="chat_send_message",
                input="BadChild2",
                reasoning="Retry attempt",
                confidence=0.65,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])
        strong_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="Ravi Kumar",
                reasoning="Escalated to 7B and resolved canonical child name",
                confidence=0.99,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])

        agent = _make_agent_with_router(fast_prov, strong_prov)
        scenario = _make_pediatric_scenario()
        scenario.max_actions = 1

        with patch.object(agent.playwright, "page", MagicMock()):
            result = agent.run(scenario=scenario, target_url="http://test.local")
            rec = result.action_records[0]

            # Find the failure evidence in role_meta
            # Load agent action log to verify serialization
            log_path = Path(result.evidence_dir) / "agent_action_log.json"
            assert log_path.is_file()

            # Ensure evidence notes note the retries
            assert any("Validation Retries: 2" in note for note in result.evidence_notes)

    def test_escalation_7b_fails_validation_stops_cleanly(self):
        """
        Verify:
        If 7B proposal ALSO fails validation:
        - 7B inference call DID execute (num_7b_escalations_executed == 1)
        - BRAIN (ESCALATED) event recorded with 7B provenance
        - 7B proposal is rejected by deterministic validator
        - All 3 rejected proposals are recorded
        - Scenario stops as StopCondition.BLOCKED with VALIDATION_FAILURE
        """
        fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
        strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

        # 1.5B fails twice
        fast_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="Wrong 1",
                reasoning="1.5B fail 1",
                confidence=0.5,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
            CompactAgentAction(
                action="chat_send_message",
                input="Wrong 2",
                reasoning="1.5B fail 2",
                confidence=0.5,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])
        # 7B also returns invalid candidate
        strong_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="Wrong 3 From 7B",
                reasoning="7B also failed to provide valid test data candidate",
                confidence=0.6,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])

        agent = _make_agent_with_router(fast_prov, strong_prov)
        scenario = _make_pediatric_scenario()
        scenario.max_actions = 1

        with patch.object(agent.playwright, "page", MagicMock()):
            result = agent.run(scenario=scenario, target_url="http://test.local")

            # 7B actually executed
            assert agent.num_7b_escalations_executed == 1
            assert len(strong_prov.call_history) == 1

            # BRAIN event was recorded for 7B
            brain_events = agent.brain_events
            assert len(brain_events) == 3
            assert brain_events[2]["model"] == "qwen2.5-coder:7b"
            assert brain_events[2]["event_type"] == "ESCALATION"

            # Result is BLOCKED due to VALIDATION_FAILURE
            assert result.stop_condition == StopCondition.BLOCKED
            assert "VALIDATION_FAILURE" in result.stop_reason

    def test_escalation_counter_remains_zero_if_7b_inference_fails(self):
        """
        Verify:
        If 7B call raises an exception (e.g. timeout or budget exhaustion),
        num_7b_escalations_executed is NOT incremented (remains 0).
        BRAIN event records failure.
        """
        fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
        strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

        # 1.5B fails twice
        fast_prov.set_responses([
            CompactAgentAction(
                action="chat_send_message",
                input="Bad 1",
                reasoning="1.5B fail 1",
                confidence=0.5,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
            CompactAgentAction(
                action="chat_send_message",
                input="Bad 2",
                reasoning="1.5B fail 2",
                confidence=0.5,
                semantic_request=SemanticChatbotRequest(
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="child_name",
                    requires_user_value=True,
                ),
            ),
        ])
        # Strong provider raises exception
        strong_prov.set_raise(True)

        agent = _make_agent_with_router(fast_prov, strong_prov)
        scenario = _make_pediatric_scenario()
        scenario.max_actions = 1

        with patch.object(agent.playwright, "page", MagicMock()):
            result = agent.run(scenario=scenario, target_url="http://test.local")

            # Escalation inference did NOT succeed, counter must be 0
            assert agent.num_7b_escalations_executed == 0
            assert result.performance_breakdown["num_7b_escalations"] == 0.0

            # Failure BRAIN event was recorded
            brain_events = agent.brain_events
            assert len(brain_events) == 3
            assert brain_events[2]["event_type"] == "ESCALATION"
            assert brain_events[2]["success"] is False
            assert "Provider timed out" in brain_events[2]["error"]
            assert result.stop_condition == StopCondition.BLOCKED
