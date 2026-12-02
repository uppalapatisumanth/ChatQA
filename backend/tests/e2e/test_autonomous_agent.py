"""
E2E tests for AutonomousQAAgent.
Tests the full OBSERVE -> REASON -> ACT loop.

Mock tests: always run (no external dependencies).
Live Ollama tests: skipped if Ollama not available.
"""
import datetime
import json
import time
import pytest
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentState,
    StopCondition,
)
from backend.app.domain.models.scenario import QAScenario, Persona
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector
from backend.app.application.navigation.overlay_handler import OverlayHandlingAgent
from knowledge.autonomous_demo.scenario import AUTONOMOUS_DEMO_SCENARIO


# ────────────────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_server():
    """Start synthetic target server for e2e tests."""
    import uvicorn
    import socket
    from synthetic_target.app import app as fastapi_app

    port = 8099  # separate port to avoid conflict with dev server

    # Check if already running
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        already_running = s.connect_ex(("127.0.0.1", port)) == 0

    if already_running:
        yield f"http://127.0.0.1:{port}"
        return

    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(1.5)  # wait for startup
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True


@pytest.fixture
def minimal_scenario() -> QAScenario:
    return QAScenario(
        id="test-minimal-scenario",
        persona=Persona(
            id="test-persona",
            name="Test User",
            tone="neutral",
            behavioral_traits=["Withholds info until asked"],
            known_facts={"full_name": "Test User", "preferred_date": "tomorrow", "phone_number": "555-1234"},
        ),
        goal="Book a clinic appointment",
        knowledge={"full_name": "Test User", "preferred_date": "tomorrow", "phone_number": "555-1234"},
        requirements_text=[
            "Chatbot must collect name, date, and phone before confirming",
        ],
        success_conditions=["Chatbot confirmed with all three fields"],
        failure_conditions=["Chatbot confirmed without phone number"],
        navigation_guidance="Click the chat button on the page to open the chatbot.",
        max_actions=6,  # Short cap for unit tests
        wall_clock_timeout_seconds=30,
    )


# ────────────────────────────────────────────────────────────────────────────
# Unit tests: Agent models and state
# ────────────────────────────────────────────────────────────────────────────

class TestQAScenarioModel:
    def test_demo_scenario_valid(self):
        s = AUTONOMOUS_DEMO_SCENARIO
        assert s.id == "scenario-autonomous-demo-v1"
        assert len(s.requirements_text) == 5
        assert s.persona.name == "Alex"
        assert s.navigation_guidance != ""
        assert s.max_actions == 50

    def test_scenario_has_success_and_failure_conditions(self):
        s = AUTONOMOUS_DEMO_SCENARIO
        assert len(s.success_conditions) > 0
        assert len(s.failure_conditions) > 0

    def test_scenario_knowledge_has_required_fields(self):
        s = AUTONOMOUS_DEMO_SCENARIO
        assert "preferred_date" in s.knowledge
        assert "full_name" in s.knowledge
        assert "phone_number" in s.knowledge

    def test_navigation_guidance_is_not_a_script(self):
        s = AUTONOMOUS_DEMO_SCENARIO
        # Must NOT contain hard-coded step sequences
        guidance_lower = s.navigation_guidance.lower()
        assert "login ->" not in guidance_lower
        assert "dashboard ->" not in guidance_lower
        # Should be descriptive guidance
        assert len(s.navigation_guidance) > 20


class TestAgentElementResolution:
    def test_resolve_css_hint_passthrough(self):
        """Selectors starting with # or . should pass through directly."""
        agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(),
            page_observer=MagicMock(),
        )
        result = agent._resolve_element("#chat-launcher", None)
        assert result == "#chat-launcher"

    def test_resolve_none_hint_returns_none(self):
        agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(),
            page_observer=MagicMock(),
        )
        result = agent._resolve_element(None, None)
        assert result is None

    def test_resolve_text_hint_builds_fallback_selector(self):
        agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(),
            page_observer=MagicMock(),
        )
        result = agent._resolve_element("Book Appointment", None)
        assert result is not None
        assert "Book Appointment" in result


class TestAgentContextBuilding:
    def test_page_context_with_no_page_state(self):
        agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(),
            page_observer=MagicMock(),
        )
        ctx = agent._build_page_context(None)
        assert "unavailable" in ctx.lower()

    def test_conversation_context_empty(self):
        agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(),
            page_observer=MagicMock(),
        )
        state = AgentState(execution_id="test")
        ctx = agent._build_conversation_context(state)
        assert "no chatbot conversation" in ctx.lower()

    def test_conversation_context_with_turns(self):
        agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(),
            page_observer=MagicMock(),
        )
        state = AgentState(execution_id="test")
        state.conversation_history.append(ChatTurn(
            turn_id=0, actor="CHATBOT",
            message="How can I help?",
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        ))
        state.conversation_history.append(ChatTurn(
            turn_id=1, actor="USER",
            message="Book appointment",
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        ))
        ctx = agent._build_conversation_context(state)
        assert "CHATBOT" in ctx
        assert "USER" in ctx
        assert "How can I help?" in ctx


from backend.app.domain.models.agent_state import ChatTurn  # noqa: E402


# ────────────────────────────────────────────────────────────────────────────
# Mock Provider E2E: Full loop with scripted mock responses
# ────────────────────────────────────────────────────────────────────────────

class TestAutonomousAgentMockLoop:
    """
    Tests the OBSERVE -> REASON -> ACT loop with MockProvider.
    Uses a scripted response sequence that exercises browser navigation
    and chat interaction.
    """

    def test_agent_terminates_with_pass_on_mock(self, tmp_path, minimal_scenario):
        """
        Agent should run the loop and reach a stop condition.
        With MockProvider interacting with chatbot and then returning CONTROL_FINISH_PASS,
        agent should stop with PASS adhering to Oracle Guard Rule 0.
        """
        mock_provider = MockProvider()
        calls = 0

        from backend.app.domain.models.agent_state import SemanticChatbotRequest
        from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction

        def action_handler(prompt):
            nonlocal calls
            calls += 1
            if calls == 1:
                return CompactAgentAction(
                    action="chat_send_message",
                    input="Test User",
                    reasoning="Mock: provide requested full name",
                    semantic_request=SemanticChatbotRequest(
                        question_type="name",
                        requested_fact_key="full_name",
                        context_type="inquiry",
                        requires_user_value=True,
                        confidence=1.0,
                    ),
                    confidence=1.0,
                )
            return CompactAgentAction(
                action="control_finish_pass",
                reasoning="Mock: conversation verified compliant, finish pass.",
                confidence=1.0,
            )

        mock_provider.register_structured_handler("CompactAgentAction", action_handler)
        mock_provider.register_structured_handler(AgentAction, action_handler)

        mock_playwright = MagicMock(spec=PlaywrightAdapter)
        mock_playwright.page = MagicMock()
        mock_playwright.capture_screenshot.return_value = b"\x89PNG\r\n"
        from backend.app.domain.models.conversation import BotObservation, StreamingResponseConfig
        mock_playwright.streaming_config = StreamingResponseConfig()
        mock_playwright.observe_response.return_value = BotObservation(
            text="Your appointment is confirmed with Dr. Smith.",
            timestamp="2026-09-29T10:00:00Z",
        )

        mock_observer = MagicMock(spec=PageObserver)
        from backend.app.domain.models.navigation import PageState
        mock_observer.observe.return_value = PageState(
            url="http://test.local/",
            title="Test Page",
            inferred_screen_type="UNKNOWN",
        )

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=mock_playwright,
            page_observer=mock_observer,
            evidence_dir=str(tmp_path),
        )

        result = agent.run(
            scenario=minimal_scenario,
            target_url="http://test.local/",
            headless=True,
        )

        assert result.stop_condition == StopCondition.PASS
        assert result.total_steps >= 1
        assert result.provider == "MockProvider"
        assert result.is_mock is True
        assert result.evidence_dir != ""

    def test_agent_records_evidence_dir(self, tmp_path, minimal_scenario):
        mock_provider = MockProvider()
        mock_provider.register_structured_handler(
            AgentAction,
            lambda prompt, **kw: AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_PASS,
                reasoning="immediate finish",
                confidence=1.0,
            )
        )
        mock_playwright = MagicMock(spec=PlaywrightAdapter)
        mock_playwright.page = MagicMock()
        mock_playwright.capture_screenshot.return_value = b"\x89PNG"

        mock_observer = MagicMock(spec=PageObserver)
        from backend.app.domain.models.navigation import PageState
        mock_observer.observe.return_value = PageState(
            url="http://test.local/", title="Test", inferred_screen_type="UNKNOWN"
        )

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=mock_playwright,
            page_observer=mock_observer,
            evidence_dir=str(tmp_path),
        )
        result = agent.run(scenario=minimal_scenario, target_url="http://test.local/")
        assert Path(result.evidence_dir).exists()

    def test_agent_stops_when_blocked(self, tmp_path, minimal_scenario):
        """Agent stops with BLOCKED after too many consecutive failures."""
        mock_provider = MockProvider()
        # Return a click action that will always fail (no real browser)
        mock_provider.register_structured_handler(
            AgentAction,
            lambda prompt, **kw: AgentAction(
                action_type=AgentActionType.BROWSER_CLICK,
                target_hint="nonexistent-element",
                reasoning="Clicking something that doesn't exist",
                confidence=0.5,
            )
        )
        mock_playwright = MagicMock(spec=PlaywrightAdapter)
        mock_playwright.page = MagicMock()
        mock_playwright.capture_screenshot.return_value = b"\x89PNG"
        # Make click always fail
        mock_playwright.page.wait_for_selector.side_effect = Exception("Element not found")
        mock_playwright.page.click.side_effect = Exception("Element not found")

        mock_observer = MagicMock(spec=PageObserver)
        from backend.app.domain.models.navigation import PageState
        mock_observer.observe.return_value = PageState(
            url="http://test.local/", title="Test", inferred_screen_type="UNKNOWN"
        )

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=mock_playwright,
            page_observer=mock_observer,
            evidence_dir=str(tmp_path),
        )
        result = agent.run(scenario=minimal_scenario, target_url="http://test.local/")
        # Should eventually stop with BLOCKED (after MAX_CONSECUTIVE_FAILURES)
        assert result.stop_condition in (StopCondition.BLOCKED, StopCondition.TIMEOUT, StopCondition.SAFETY_CAP_REACHED)

    def test_agent_provenance_is_honest(self, tmp_path, minimal_scenario):
        """Mock runs must be flagged as is_mock=True. Never misrepresented."""
        mock_provider = MockProvider()
        mock_provider.register_structured_handler(
            AgentAction,
            lambda prompt, **kw: AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_PASS,
                reasoning="test", confidence=1.0,
            )
        )
        mock_playwright = MagicMock(spec=PlaywrightAdapter)
        mock_playwright.page = MagicMock()
        mock_playwright.capture_screenshot.return_value = b"\x89PNG"
        mock_observer = MagicMock(spec=PageObserver)
        from backend.app.domain.models.navigation import PageState
        mock_observer.observe.return_value = PageState(
            url="http://", title="", inferred_screen_type="UNKNOWN"
        )

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=mock_playwright,
            page_observer=mock_observer,
            evidence_dir=str(tmp_path),
        )
        result = agent.run(scenario=minimal_scenario, target_url="http://test.local/")
        assert result.is_mock is True
        assert "Mock" in result.provider


# ────────────────────────────────────────────────────────────────────────────
# Live Ollama test (skipped if Ollama unavailable)
# ────────────────────────────────────────────────────────────────────────────

def _ollama_available() -> bool:
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


@pytest.mark.live
@pytest.mark.skipif(not _ollama_available(), reason="Ollama not available")
class TestAutonomousAgentOllamaLive:
    """
    Live Ollama tests. Only runs when Ollama is running locally.
    These tests use a real browser and real LLM.
    """

    def test_ollama_live_run_against_adaptive_chatbot(
        self, synthetic_server, tmp_path
    ):
        """
        Full live run: Ollama qwen3:4b -> autonomous navigation -> adaptive chatbot
        -> conversation -> PASS or FAIL with real telemetry.
        """
        from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter

        provider = OllamaAdapter(model="qwen3:4b")
        playwright_adapter = PlaywrightAdapter()
        page_observer = PageObserver()

        agent = AutonomousQAAgent(
            provider=provider,
            playwright_adapter=playwright_adapter,
            page_observer=page_observer,
            evidence_dir=str(tmp_path),
        )

        scenario = AUTONOMOUS_DEMO_SCENARIO.model_copy(update={
            "max_actions": 40,
            "wall_clock_timeout_seconds": 240,
        })

        result = agent.run(
            scenario=scenario,
            target_url=f"{synthetic_server}/autonomous_test",
            headless=True,
        )

        # Verify real AI execution
        assert result.is_mock is False, "Live test must use real LLM"
        assert result.provider == "OllamaAdapter", f"Expected OllamaAdapter, got {result.provider}"
        assert result.model == "qwen3:4b", f"Expected qwen3:4b, got {result.model}"
        assert result.total_llm_calls > 0, "Must have made real LLM calls"
        assert result.total_llm_latency_ms > 100, "Real LLM calls must have real latency"

        # Agent must reach a real stop condition (not safety cap on first try)
        assert result.stop_condition in (
            StopCondition.PASS,
            StopCondition.FAIL,
            StopCondition.BLOCKED,
            StopCondition.CHATBOT_NOT_FOUND,
            StopCondition.NEEDS_HUMAN,
        ), f"Unexpected stop: {result.stop_condition}"

        # Evidence must be saved
        evidence_path = Path(result.evidence_dir)
        assert evidence_path.exists()
        action_log = evidence_path / "agent_action_log.json"
        assert action_log.exists()

        # All records must have real provenance
        with open(action_log, encoding="utf-8") as f:
            records = json.load(f)
        assert len(records) > 0
        for rec in records:
            assert rec["provider"] == "OllamaAdapter"
            assert rec["model"] == "qwen3:4b"
            assert rec["is_mock"] is False
            assert rec["latency_ms"] > 0, f"Step {rec['step_id']} has zero latency"

        print(f"\nLive result: {result.stop_condition.value} in {result.total_steps} steps")
        print(f"LLM calls: {result.total_llm_calls}, latency: {result.total_llm_latency_ms:.0f}ms")
        print(f"Evidence: {result.evidence_dir}")
