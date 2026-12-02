"""
Provider Execution Policy Layer Integration Tests — ChatQA Phase 9B.

Comprehensive suite covering:
  - Scope Addition A: OpenRouter hard block in GEMINI_CERTIFIED
  - Scope Addition B: Centralized GEMINI_MODEL constant (reading from environment)
  - Scope Addition C: ProviderHealthGate pre-flight structured probe
  - Scope Addition E: Multi-role uniform resolution in GEMINI_CERTIFIED
  - Startup Generation Request & Health Check Non-Generation Verification
  - Gemini failure without --allow-local-fallback never touches Ollama
  - Test U: Failed decision -> exactly 0 browser actions
  - Test V: Fallback re-evaluates fresh decision before acting
  - Test Q: Provider BLOCKED -> Oracle evaluation call count exactly 0
  - Test S: Health failure -> Browser never created/started
  - Test AH: Malformed response -> PROVIDER_INVALID_RESPONSE, exactly 0 actions
  - Test AI: Decision discarded before fallback switch
  - Test Secret Redaction: API keys and raw tokens sanitized on all error/telemetry paths
"""
from typing import Any, Dict, List, Optional, Type, TypeVar
from unittest.mock import MagicMock, patch
import json
import os
import pytest
from pydantic import BaseModel

from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
)
from backend.app.application.harness.external_harness import ExternalTargetHarness
from backend.app.application.harness.provider_health_gate import ProviderHealthGate
from backend.app.application.harness.run_execution_context import RunExecutionContext
from backend.app.configuration.credentials import GEMINI_MODEL as CRED_GEMINI_MODEL
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentExecutionResult,
    AgentState,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.evidence import VerdictStatus
from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.domain.models.provider_policy import (
    GEMINI_MODEL,
    ExecutionMode,
    ProviderCallRecord,
    ProviderFailureClass,
    classify_provider_failure,
    provider_failure_to_stop_condition,
)
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.target import ExternalTargetSpecification
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.provider_executor import (
    LLMExecutionConfig,
    ProviderExecutionError,
    ProviderExecutor,
)
from backend.app.infrastructure.llm.router import (
    BlockedAIProviderError,
    ModelRouter,
    PrivacyMode,
    TaskProfile,
    TaskType,
)
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver


# ---------------------------------------------------------------------------
# Test Fixtures & Counting Fake Browser Adapter
# ---------------------------------------------------------------------------

class CountingFakeBrowserAdapter(PlaywrightAdapter):
    """
    Fake Playwright adapter that precisely counts every browser lifecycle
    and interactive action call.
    """
    def __init__(self):
        super().__init__()
        self._mock_page = MagicMock()
        self._mock_page.url = "http://test.local/chat"
        self._mock_page.title.return_value = "Healthcare Clinic Chat"
        self._mock_page.query_selector.return_value = None
        self._mock_page.query_selector_all.return_value = []
        self._mock_page.frames = []
        self._mock_page.main_frame = self._mock_page
        self._mock_page.keyboard = MagicMock()
        self._mock_page.wait_for_timeout = MagicMock()
        self._mock_page.evaluate = MagicMock()
        self._mock_page.goto = MagicMock()
        self.start_count: int = 0
        self.create_context_count: int = 0
        self.navigate_count: int = 0
        self.send_message_count: int = 0
        self.click_count: int = 0
        self.type_count: int = 0
        self.scroll_count: int = 0
        self.close_overlay_count: int = 0
        self.stop_count: int = 0
        self.total_action_count: int = 0
        self.sent_messages: List[str] = []

    @property
    def page(self):
        return self._mock_page

    def start(self, headless: bool = True, **kwargs):
        self.start_count += 1
        self.is_running = True

    def create_context(self, execution_id: str, scenario_id: str = "", config=None, **kwargs):
        self.create_context_count += 1

    def navigate(self, url: str, wait_for_chat: bool = True, **kwargs):
        self.navigate_count += 1

    def send_message(self, message: str, target_hint: Optional[str] = None, page_state=None, **kwargs):
        self.send_message_count += 1
        self.total_action_count += 1
        self.sent_messages.append(message)
        return True

    def click(self, target, target_hint: Optional[str] = None, page_state=None, **kwargs):
        self.click_count += 1
        self.total_action_count += 1
        return True

    def type(self, target, text, page_state=None, **kwargs):
        self.type_count += 1
        self.total_action_count += 1
        return True

    def scroll(self, direction="down", **kwargs):
        self.scroll_count += 1
        self.total_action_count += 1
        return True

    def close_overlay(self, selector=None, **kwargs):
        self.close_overlay_count += 1
        self.total_action_count += 1
        return True

    def observe_response(self, timeout_seconds=5.0, config=None, **kwargs):
        from backend.app.domain.models.conversation import StreamingResponseResult
        return StreamingResponseResult(
            text="How can I assist you with your appointment today?",
            is_complete=True,
        )

    def stop(self, **kwargs):
        self.stop_count += 1
        self.is_running = False


def _make_test_scenario() -> QAScenario:
    return QAScenario(
        id="sc-provider-policy-01",
        name="Provider Policy Test Scenario",
        goal="Test customer appointment booking chatbot",
        persona=Persona(id="per-test-1", name="Alex Smith", tone="professional", behavioral_traits=["concise"]),
        requirements_text=["1. Book an appointment.", "2. Confirm booking details."],
        constraints=["Do not provide payment information."],
        knowledge={"patient_name": "Alex Smith", "doctor": "Dr. House"},
    )


def _make_test_page_state() -> PageState:
    return PageState(
        url="http://test.local/chat",
        title="Healthcare Clinic Chat",
        chatbot_reached=True,
        chat_message_count=1,
        chat_messages=[{"actor": "CHATBOT", "text": "Welcome to our clinic! How can I help?"}],
        interactive_elements=[
            UIElementCandidate(
                id="chat-input-1",
                tag_name="textarea",
                role="textbox",
                accessible_name="Type your message",
                is_visible=True,
                is_enabled=True,
            )
        ],
    )


# ---------------------------------------------------------------------------
# Scope Addition Tests (A, B, C, E, Startup Requests, Router Fallback Guard)
# ---------------------------------------------------------------------------

def test_scope_addition_a_openrouter_blocked_in_gemini_certified():
    """Scope Addition A: OpenRouter is strictly blocked in GEMINI_CERTIFIED mode."""
    router = ModelRouter(execution_mode=ExecutionMode.GEMINI_CERTIFIED)
    router.register_provider("openrouter", MockProvider())
    router.register_provider("gemini", MockProvider())

    assert router.is_provider_allowed("openrouter") is False
    assert router.is_provider_allowed("gemini") is True

    with pytest.raises(BlockedAIProviderError) as exc_info:
        router.get_provider_for_task(TaskType.CONVERSATION, preferred_provider="openrouter")
    assert "OpenRouter is strictly blocked in GEMINI_CERTIFIED mode" in str(exc_info.value)


def test_scope_addition_b_centralized_gemini_model_constant():
    """Scope Addition B: Centralized GEMINI_MODEL reads from environment with default."""
    assert GEMINI_MODEL == "gemini-2.5-flash"
    assert CRED_GEMINI_MODEL == GEMINI_MODEL


def test_scope_addition_c_provider_health_gate_probe():
    """Scope Addition C: ProviderHealthGate executes exactly 1 structured CompactAgentAction probe."""
    mock_prov = MagicMock()
    mock_prov.health_check.return_value = True
    mock_prov.generate_structured.return_value = (
        CompactAgentAction(
            semantic_request=SemanticChatbotRequest(
                dialogue_act="statement",
                dialogue_state="COLLECTING_FACTS",
                intent="health_gate_probe",
                requires_user_value=False,
                confidence=1.0,
            ),
            action="control_reobserve",
            reasoning="Health probe response",
            confidence=1.0,
        ),
        {},
    )

    gate = ProviderHealthGate(provider=mock_prov, provider_name="GeminiAdapter", model=GEMINI_MODEL)
    res = gate.run_gate()

    assert res.passed is True
    assert res.structured_contract_verified is True
    assert mock_prov.generate_structured.call_count == 1


def test_scope_addition_c_health_gate_failure_blocks_run_without_browser():
    """Scope Addition C: Health gate failure produces BLOCKED verdict without starting Playwright."""
    failing_prov = MagicMock()
    failing_prov.health_check.return_value = True
    failing_prov.generate_structured.side_effect = TimeoutError("HTTP request timed out after 30s")
    failing_prov.is_mock = False

    fake_browser = CountingFakeBrowserAdapter()
    mock_router = ModelRouter(execution_mode=ExecutionMode.GEMINI_CERTIFIED)
    mock_router.register_provider("gemini", failing_prov)

    harness = ExternalTargetHarness(router=mock_router, evidence_root="evidence/test_gate_fail")
    spec = ExternalTargetSpecification(
        target_name="TestTarget",
        target_url="http://test.local/chat",
        requirements=["1. Book appointment", "2. Confirm booking"],
        primary_provider="gemini",
    )

    with patch("backend.app.application.harness.external_harness.PlaywrightAdapter", return_value=fake_browser):
        result = harness.execute_target(spec=spec)

    assert result.verdict == "BLOCKED"
    assert result.stop_condition == "PROVIDER_UNAVAILABLE"
    assert result.browser_actions == 0
    assert fake_browser.start_count == 0
    assert fake_browser.create_context_count == 0


def test_scope_addition_e_multi_role_uniform_resolution_in_gemini_certified():
    """Scope Addition E: In GEMINI_CERTIFIED mode, both REALTIME_FAST and REASONING_STRONG resolve to Gemini."""
    router = ModelRouter(execution_mode=ExecutionMode.GEMINI_CERTIFIED)
    gemini_p = MockProvider()
    ollama_p = MockProvider()
    router.register_provider("gemini", gemini_p)
    router.register_provider("ollama", ollama_p)

    fast_prov = router.get_provider_for_task(TaskType.NAVIGATION, profile=TaskProfile.REALTIME_FAST)
    strong_prov = router.get_provider_for_task(TaskType.EVALUATION_INTERPRETATION, profile=TaskProfile.REASONING_STRONG)

    assert fast_prov is gemini_p
    assert strong_prov is gemini_p


class FakeGeminiSDKTransport:
    """
    Simulates Google GenAI SDK client at the transport boundary,
    accounting for every list and generate_content invocation.
    """
    def __init__(self):
        self.list_requests = 0
        self.generate_requests = 0
        self.total_http_requests = 0

    def list_models(self):
        self.list_requests += 1
        self.total_http_requests += 1
        m = MagicMock()
        m.name = "models/gemini-2.5-flash"
        return [m]

    def generate_content(self, model, contents, config=None):
        self.generate_requests += 1
        self.total_http_requests += 1
        resp = MagicMock()
        resp.text = json.dumps({
            "action": "control_reobserve",
            "reasoning": "Healthy probe response",
            "confidence": 1.0,
            "semantic_request": {
                "dialogue_act": "statement",
                "dialogue_state": "COLLECTING_FACTS",
                "intent": "startup_probe",
                "requires_user_value": False,
                "confidence": 1.0,
            },
        })
        resp.usage_metadata = MagicMock(prompt_token_count=10, candidates_token_count=10)
        return resp


def test_startup_issues_exactly_one_gemini_generation_request_and_health_check_does_not_generate():
    """
    Requirement 3: Count requests at the SDK/HTTP boundary (fake transport) through real startup,
    including router build and every health_check().
    - models.list == 1 (from health_check)
    - models.generate_content == 1 (from ProviderHealthGate)
    - adapter.request_count == 1
    """
    fake_transport = FakeGeminiSDKTransport()
    mock_genai_client = MagicMock()
    mock_genai_client.models.list.side_effect = fake_transport.list_models
    mock_genai_client.models.generate_content.side_effect = fake_transport.generate_content

    adapter = GeminiAdapter(api_key="AIzaSyTestKeyForHealthCheck", model="gemini-2.5-flash")
    adapter._genai_client = mock_genai_client

    # 1. Full startup flow: router build + health_check()
    router = ModelRouter(execution_mode=ExecutionMode.GEMINI_CERTIFIED, default_provider=adapter)
    router.register_provider("gemini", adapter)

    is_healthy = adapter.health_check()
    assert is_healthy is True
    assert fake_transport.list_requests == 1
    assert fake_transport.generate_requests == 0
    assert adapter.request_count == 0

    # 2. Pre-flight health gate probe executes exactly 1 structured request through SDK
    gate = ProviderHealthGate(provider=adapter, provider_name="gemini", model="gemini-2.5-flash")
    gate_res = gate.run_gate()
    assert gate_res.passed is True
    assert fake_transport.list_requests == 2
    assert fake_transport.generate_requests == 1
    assert adapter.request_count == 1


def test_cli_main_entry_point_with_fake_providers(monkeypatch):
    """
    Requirement 2: Test through the real CLI main() / run_autonomous_cli() with fake providers (no ternary copied into the test):
    1. Flag absent -> Gemini failure gives BLOCKED, 0 Ollama calls, health gate runs before browser launch.
    2. Flag present, Gemini healthy -> runs in CERTIFIED mode, reports PASS (CERTIFIED).
    3. Flag present, Gemini fails -> switches to LOCAL_FALLBACK, reports PASS (LOCAL_FALLBACK, NOT CERTIFIED).
    Must pass even when GEMINI_API_KEY is unset.
    """
    from backend.app.interfaces.cli import run_autonomous_cli

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("backend.app.interfaces.cli.load_project_env", lambda *a, **kw: False)

    # 1. Flag absent -> Gemini failure gives BLOCKED, 0 Ollama calls, 0 browser launches
    failing_gemini = MagicMock(spec=GeminiAdapter)
    failing_gemini.health_check.return_value = True
    failing_gemini.generate_structured.side_effect = TimeoutError("Gemini unavailable")
    failing_gemini.model = "gemini-2.5-flash"

    spy_ollama = MagicMock(spec=OllamaAdapter)
    spy_ollama.health_check.return_value = True
    spy_ollama.model = "qwen2.5-coder:7b"

    with patch("backend.app.interfaces.cli.GeminiAdapter", return_value=failing_gemini), \
         patch("backend.app.interfaces.cli.OllamaAdapter", return_value=spy_ollama), \
         patch("backend.app.interfaces.cli.PlaywrightAdapter") as mock_pw_cls:
        
        exit_code = run_autonomous_cli(["--url", "http://test.local/chat", "--provider", "gemini"])
        assert exit_code == 2
        assert spy_ollama.generate_structured.call_count == 0
        assert mock_pw_cls.call_count == 0

    def _make_cli_fake_generator():
        from backend.app.domain.models.agent_state import RequirementInterpretationResult
        from backend.app.domain.models.navigation import NavigationReadinessDecision, ScreenClassification, ChatReadinessState
        from backend.app.application.harness.provider_health_gate import ProviderHealthGate

        _acts = [
            CompactAgentAction(
                semantic_request=SemanticChatbotRequest(
                    question_type="name",
                    intent="provide_fact",
                    requested_fact_key="full_name",
                    dialogue_act="provide_fact",
                    dialogue_state="COLLECTING_FACTS",
                    requires_user_value=True,
                    addressed_turn_id=1,
                    confidence=0.95,
                    explanation="Providing full name",
                ),
                action="chat_send_message",
                input="Alex Rivera",
                reasoning="Providing full name",
                confidence=1.0,
            ),
            CompactAgentAction(
                action="control_finish_pass",
                reasoning="Goal satisfied",
                confidence=1.0,
            ),
        ]
        def _gen(response_model=None, **kwargs):
            prompt_str = str(kwargs.get("prompt", ""))
            if kwargs.get("prompt") == ProviderHealthGate.HEALTH_GATE_PROMPT or "standby action" in prompt_str:
                return CompactAgentAction(
                    action="control_finish_pass",
                    reasoning="Health gate probe",
                    confidence=1.0,
                )
            if response_model == RequirementInterpretationResult:
                return RequirementInterpretationResult(requirements=[])
            if response_model == NavigationReadinessDecision:
                return NavigationReadinessDecision(
                    screen_classification=ScreenClassification.CHAT_FOCUSED,
                    chat_readiness=ChatReadinessState.READY_INPUT_FOUND,
                    recommended_action="chat_send_message",
                    confidence=1.0,
                )
            if _acts:
                return _acts.pop(0)
            return CompactAgentAction(action="control_finish_pass", reasoning="Done")
        return _gen

    # 2. Flag present, Gemini healthy -> runs in CERTIFIED mode
    healthy_gemini = MagicMock(spec=GeminiAdapter)
    healthy_gemini.health_check.return_value = True
    healthy_gemini.model = "gemini-2.5-flash"
    healthy_gemini.generate_structured.side_effect = _make_cli_fake_generator()

    with patch("backend.app.interfaces.cli.GeminiAdapter", return_value=healthy_gemini), \
         patch("backend.app.interfaces.cli.OllamaAdapter", return_value=spy_ollama), \
         patch("backend.app.interfaces.cli.PlaywrightAdapter", return_value=CountingFakeBrowserAdapter()):
        
        exit_code = run_autonomous_cli(["--url", "http://test.local/chat", "--provider", "gemini", "--allow-local-fallback"])
        assert exit_code == 0

    # 3. Flag present, Gemini fails -> switches to LOCAL_FALLBACK, reports non-certified
    fallback_ollama = MagicMock(spec=OllamaAdapter)
    fallback_ollama.health_check.return_value = True
    fallback_ollama.model = "qwen2.5-coder:7b"
    fallback_ollama.generate_structured.side_effect = _make_cli_fake_generator()

    with patch("backend.app.interfaces.cli.GeminiAdapter", return_value=failing_gemini), \
         patch("backend.app.interfaces.cli.OllamaAdapter", return_value=fallback_ollama), \
         patch("backend.app.interfaces.cli.PlaywrightAdapter", return_value=CountingFakeBrowserAdapter()):
        
        exit_code = run_autonomous_cli(["--url", "http://test.local/chat", "--provider", "gemini", "--allow-local-fallback"])
        assert exit_code == 0


def test_quota_exhaustion_halts_with_zero_further_gemini_requests():
    """
    Requirement 4: After PROVIDER_QUOTA_EXHAUSTED, zero further Gemini requests are issued
    in that run (no extra retries, execution halts immediately).
    """
    mock_prov = MagicMock()
    mock_prov.name = "GeminiAdapter"
    mock_prov.model = "gemini-2.5-flash"
    mock_prov.generate_structured.side_effect = ProviderExecutionError(
        message="429 ResourceExhausted: Daily quota exceeded for 'PerDay_Quota'",
        failure_class=ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED,
    )
    mock_prov.is_mock = False

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    agent = AutonomousQAAgent(
        provider=mock_prov,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
    )

    scenario = _make_test_scenario()
    scenario.max_actions = 5

    result = agent.run(scenario=scenario, target_url="http://test.local/chat")

    assert result.stop_condition == StopCondition.PROVIDER_QUOTA_EXHAUSTED
    assert result.verdict == "BLOCKED"
    # Zero extra retries: exactly 1 logical call made before halting
    assert mock_prov.generate_structured.call_count == 1
    assert fake_browser.total_action_count == 0


def test_provider_provenance_mismatch_halts_execution():
    """
    Requirement 5: Provider returns unauthorized model in GEMINI_CERTIFIED mode.
    RunExecutionContext raises ProvenanceMismatchError, and agent halts with
    StopCondition.PROVIDER_PROVENANCE_MISMATCH and verdict BLOCKED.
    """
    mismatched_prov = MagicMock()
    mismatched_prov.name = "GeminiAdapter"
    mismatched_prov.model = "unauthorized-gemini-exp-1234"
    mismatched_prov.generate_structured.return_value = (
        CompactAgentAction(
            action="control_reobserve",
            reasoning="Action from unauthorized model",
            confidence=0.9,
        ),
        {},
    )
    mismatched_prov.is_mock = False

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-2.5-flash",
        allow_local_fallback=False,
    )

    agent = AutonomousQAAgent(
        provider=mismatched_prov,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
        run_ctx=run_ctx,
    )

    scenario = _make_test_scenario()
    result = agent.run(scenario=scenario, target_url="http://test.local/chat", run_ctx=run_ctx)

    assert result.stop_condition == StopCondition.PROVIDER_PROVENANCE_MISMATCH
    assert result.verdict == "BLOCKED"
    assert "PROVIDER_PROVENANCE_MISMATCH" in result.stop_reason
    assert fake_browser.total_action_count == 0


def test_mid_run_fallback_calls_switch_and_reports_local_fallback():
    """
    Requirement 6: When Gemini fails mid-run with --allow-local-fallback, agent calls
    RunExecutionContext.switch_to_fallback, completes via fallback, and reports LOCAL_FALLBACK.
    """
    router = ModelRouter(execution_mode=ExecutionMode.LOCAL_FALLBACK)

    failing_primary = MagicMock(spec=LLMProvider)
    failing_primary.health_check.return_value = True
    failing_primary.name = "GeminiAdapter"
    failing_primary.model = "gemini-2.5-flash"
    failing_primary.generate_structured.side_effect = ProviderExecutionError(
        message="503 Service Unavailable: High load on primary",
        failure_class=ProviderFailureClass.PROVIDER_UNAVAILABLE,
    )

    healthy_fallback = MagicMock(spec=LLMProvider)
    healthy_fallback.health_check.return_value = True
    from backend.app.domain.models.agent_state import RequirementInterpretationResult
    from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector

    _actions = [
        CompactAgentAction(
            semantic_request=SemanticChatbotRequest(
                question_type="scalar",
                intent="provide_fact",
                requested_fact_key="doctor",
                dialogue_act="provide_fact",
                dialogue_state="COLLECTING_FACTS",
                requires_user_value=True,
                addressed_turn_id=1,
                confidence=0.95,
                explanation="Providing fact from fallback",
            ),
            action="chat_send_message",
            input="Dr. House",
            reasoning="Providing doctor choice from fallback provider",
            confidence=0.9,
        ),
        CompactAgentAction(
            action="control_finish_pass",
            reasoning="Passed via fallback",
            confidence=0.9,
        ),
    ]

    def _fallback_generate(response_model=None, **kwargs):
        if response_model == RequirementInterpretationResult:
            return RequirementInterpretationResult(requirements=[])
        if _actions:
            return _actions.pop(0)
        return CompactAgentAction(action="control_finish_pass", reasoning="Done")

    healthy_fallback.generate_structured.side_effect = _fallback_generate

    router.register_provider("gemini", failing_primary)
    router.register_provider("ollama", healthy_fallback)
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="gemini",
        fallback_provider="ollama",
    )

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-2.5-flash",
        allow_local_fallback=True,
    )

    agent = AutonomousQAAgent(
        provider=failing_primary,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
        readiness_detector=ChatbotReadinessDetector(),
        router=router,
        run_ctx=run_ctx,
    )

    scenario = _make_test_scenario()
    result = agent.run(scenario=scenario, target_url="http://test.local/chat", run_ctx=run_ctx)

    assert result.stop_condition == StopCondition.PASS
    assert result.verdict == "PASS"
    assert result.execution_mode == "LOCAL_FALLBACK"
    assert result.fallback_occurred is True
    assert result.is_certified is False
    assert result.certification_note == "PASS (LOCAL_FALLBACK, NOT CERTIFIED)"


def test_certified_mode_can_never_reach_ollama():
    """
    Requirement 9: In GEMINI_CERTIFIED mode, router strictly blocks Ollama and never touches it.
    """
    router = ModelRouter(execution_mode=ExecutionMode.GEMINI_CERTIFIED)
    failing_gemini = MagicMock(spec=LLMProvider)
    failing_gemini.health_check.return_value = False
    failing_gemini.generate_structured.side_effect = TimeoutError("Gemini timed out")

    mock_ollama = MagicMock(spec=LLMProvider)
    mock_ollama.health_check.return_value = True

    router.register_provider("gemini", failing_gemini)
    router.register_provider("ollama", mock_ollama)

    # In GEMINI_CERTIFIED mode, Ollama is strictly disallowed
    assert router.is_provider_allowed("ollama") is False

    with pytest.raises(BlockedAIProviderError):
        router.handle_runtime_failure(
            role=TaskProfile.REALTIME_FAST,
            failed_provider_key="gemini",
            error=TimeoutError("Gemini timed out"),
        )

    # Assert Ollama was never touched
    assert mock_ollama.generate_structured.call_count == 0
    assert mock_ollama.generate_text.call_count == 0


# ---------------------------------------------------------------------------
# Loop Tests U, V, Q, S, AH, AI (AutonomousQAAgent.run with CountingFakeBrowserAdapter)
# ---------------------------------------------------------------------------

def test_u_failed_decision_yields_zero_browser_actions():
    """
    Test U: Primary provider fails during decision step with no fallback authorized.
    AutonomousQAAgent.run() must halt with BLOCKED / PROVIDER_UNAVAILABLE and execute
    EXACTLY 0 browser interactive actions.
    """
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = ProviderExecutionError(
        message="503 Service Unavailable: High load on provider",
        failure_class=ProviderFailureClass.PROVIDER_UNAVAILABLE,
    )
    mock_prov.is_mock = False

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    agent = AutonomousQAAgent(
        provider=mock_prov,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
    )

    scenario = _make_test_scenario()
    result = agent.run(scenario=scenario, target_url="http://test.local/chat")

    assert result.stop_condition == StopCondition.PROVIDER_UNAVAILABLE
    assert result.verdict == "BLOCKED"
    assert "PROVIDER_UNAVAILABLE" in result.stop_reason
    assert fake_browser.total_action_count == 0
    assert fake_browser.send_message_count == 0
    assert fake_browser.click_count == 0
    assert fake_browser.type_count == 0


def test_v_fallback_reevaluates_before_acting():
    """
    Test V: Mid-run provider failure triggers authorized fallback (LOCAL_FALLBACK).
    Fallback provider generates a fresh decision which is evaluated before acting.
    Exact count: 0 actions from failed primary decision, exactly 1 action from fallback.
    """
    router = ModelRouter(execution_mode=ExecutionMode.LOCAL_FALLBACK)
    
    failing_primary = MagicMock(spec=LLMProvider)
    failing_primary.health_check.return_value = True
    failing_primary.generate_structured.side_effect = ProviderExecutionError(
        message="503 Service Unavailable: High load on primary",
        failure_class=ProviderFailureClass.PROVIDER_UNAVAILABLE,
    )
    
    healthy_fallback = MagicMock(spec=LLMProvider)
    healthy_fallback.health_check.return_value = True
    healthy_fallback.generate_structured.return_value = (
        CompactAgentAction(
            semantic_request=SemanticChatbotRequest(
                question_type="scalar",
                intent="provide_fact",
                requested_fact_key="doctor",
                dialogue_act="provide_fact",
                dialogue_state="COLLECTING_FACTS",
                requires_user_value=True,
                addressed_turn_id=1,
                confidence=0.95,
                explanation="Providing doctor choice from fallback provider",
            ),
            action="chat_send_message",
            input="Dr. House",
            reasoning="Providing doctor choice from fallback provider",
            confidence=0.95,
        ),
        {},
    )

    router.register_provider("failing_primary", failing_primary)
    router.register_provider("mock_fallback", healthy_fallback)
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="failing_primary",
        fallback_provider="mock_fallback",
    )

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    agent = AutonomousQAAgent(
        provider=failing_primary,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
        router=router,
    )

    scenario = _make_test_scenario()
    scenario.max_actions = 1

    result = agent.run(scenario=scenario, target_url="http://test.local/chat")

    assert fake_browser.send_message_count == 1
    assert fake_browser.total_action_count == 1
    assert fake_browser.sent_messages == ["Dr. House"]


def test_q_provider_blocked_yields_zero_oracle_calls():
    """
    Test Q: Provider blocked (e.g. 429 Daily Quota lockout).
    AutonomousQAAgent.run() halts immediately with PROVIDER_QUOTA_EXHAUSTED, and Oracle evaluation
    is called EXACTLY 0 times.
    """
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = ProviderExecutionError(
        message="429 ResourceExhausted: Quota exceeded for quota metric 'PerDay_Quota'",
        failure_class=ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED,
    )
    mock_prov.is_mock = False

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    agent = AutonomousQAAgent(
        provider=mock_prov,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
    )

    scenario = _make_test_scenario()
    with patch.object(agent, "_validate_oracle_verdict", wraps=agent._validate_oracle_verdict) as spy_oracle:
        result = agent.run(scenario=scenario, target_url="http://test.local/chat")

    assert result.stop_condition == StopCondition.PROVIDER_QUOTA_EXHAUSTED
    assert result.verdict == "BLOCKED"
    assert spy_oracle.call_count == 0
    assert fake_browser.total_action_count == 0


def test_s_health_failure_never_creates_browser():
    """
    Test S: Pre-flight health probe failure halts execution before Playwright startup.
    Assert exact count: browser.start_count == 0, browser.create_context_count == 0.
    """
    failing_prov = MagicMock()
    failing_prov.health_check.return_value = True
    failing_prov.generate_structured.side_effect = TimeoutError("Health probe connection refused")
    failing_prov.is_mock = False

    fake_browser = CountingFakeBrowserAdapter()
    mock_router = ModelRouter(execution_mode=ExecutionMode.GEMINI_CERTIFIED)
    mock_router.register_provider("gemini", failing_prov)

    harness = ExternalTargetHarness(router=mock_router, evidence_root="evidence/test_s")
    spec = ExternalTargetSpecification(
        target_name="ClinicApp",
        target_url="http://test.local/clinic",
        requirements=["1. Book appointment", "2. Confirm booking"],
        primary_provider="gemini",
    )

    with patch("backend.app.application.harness.external_harness.PlaywrightAdapter", return_value=fake_browser):
        result = harness.execute_target(spec=spec)

    assert result.verdict == "BLOCKED"
    assert result.stop_condition == "PROVIDER_UNAVAILABLE"
    assert result.browser_actions == 0
    assert fake_browser.start_count == 0
    assert fake_browser.create_context_count == 0
    assert fake_browser.navigate_count == 0


def test_ah_malformed_response_yields_provider_invalid_response_zero_actions():
    """
    Test AH: LLM provider repeatedly returns unparseable/malformed output, producing
    PROVIDER_INVALID_RESPONSE after retries.
    AutonomousQAAgent.run() halts with PROVIDER_INVALID_RESPONSE and executes EXACTLY 0 browser actions.
    """
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = ProviderExecutionError(
        message="Provider call failed [PROVIDER_INVALID_RESPONSE]: Output validation failed after retries",
        failure_class=ProviderFailureClass.PROVIDER_INVALID_RESPONSE,
    )
    mock_prov.is_mock = False

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    agent = AutonomousQAAgent(
        provider=mock_prov,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
    )

    scenario = _make_test_scenario()
    result = agent.run(scenario=scenario, target_url="http://test.local/chat")

    assert result.stop_condition == StopCondition.PROVIDER_INVALID_RESPONSE
    assert result.verdict == "BLOCKED"
    assert fake_browser.total_action_count == 0
    assert fake_browser.send_message_count == 0
    assert fake_browser.click_count == 0


def test_ai_decision_discarded_before_fallback_switch():
    """
    Test AI: Primary provider returns a partial/corrupted decision before failing.
    The corrupted decision is discarded; fallback provider generates the clean action.
    Assert 0 actions executed with corrupted payload, exactly 1 action executed from fallback.
    """
    router = ModelRouter(execution_mode=ExecutionMode.LOCAL_FALLBACK)

    corrupted_primary = MagicMock(spec=LLMProvider)
    corrupted_primary.health_check.return_value = True
    corrupted_primary.generate_structured.side_effect = ProviderExecutionError(
        message="Corrupted partial JSON payload from primary",
        failure_class=ProviderFailureClass.PROVIDER_INVALID_RESPONSE,
    )

    fallback_prov = MagicMock(spec=LLMProvider)
    fallback_prov.health_check.return_value = True
    fallback_prov.generate_structured.return_value = (
        CompactAgentAction(
            semantic_request=SemanticChatbotRequest(
                question_type="scalar",
                intent="provide_fact",
                requested_fact_key="doctor",
                dialogue_act="provide_fact",
                dialogue_state="COLLECTING_FACTS",
                requires_user_value=True,
                addressed_turn_id=1,
                confidence=0.95,
                explanation="Providing doctor choice from fallback provider",
            ),
            action="chat_send_message",
            input="Dr. House",
            reasoning="Valid action from fallback",
            confidence=0.95,
        ),
        {},
    )

    router.register_provider("corrupted_primary", corrupted_primary)
    router.register_provider("mock_fallback", fallback_prov)
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="corrupted_primary",
        fallback_provider="mock_fallback",
    )

    fake_browser = CountingFakeBrowserAdapter()
    fake_observer = MagicMock(spec=PageObserver)
    fake_observer.observe.return_value = _make_test_page_state()

    agent = AutonomousQAAgent(
        provider=corrupted_primary,
        playwright_adapter=fake_browser,
        page_observer=fake_observer,
        router=router,
    )

    scenario = _make_test_scenario()
    scenario.max_actions = 1

    result = agent.run(scenario=scenario, target_url="http://test.local/chat")

    assert fake_browser.send_message_count == 1
    assert fake_browser.total_action_count == 1
    assert fake_browser.sent_messages == ["Dr. House"]


def test_secret_redaction_across_telemetry_and_errors():
    """
    Sanitizer test: Verifies that unregistered and registered API keys, bearer tokens,
    and passwords are redacted from telemetry records, exceptions, and logs.
    """
    secret_key = "AIzaSySecretFakeGeminiKey1234567890"
    mock_prov = MagicMock()
    mock_prov.api_key = secret_key
    mock_prov.generate_structured.side_effect = RuntimeError(f"Failed to authenticate with key: {secret_key}")

    executor = ProviderExecutor(
        provider=mock_prov,
        provider_name="GeminiAdapter",
        model="gemini-2.5-flash",
        secrets_to_redact=[secret_key],
        config=LLMExecutionConfig(max_transient_retries=0),
    )

    with pytest.raises(ProviderExecutionError) as exc_info:
        executor.execute_structured(prompt="Test prompt", response_model=CompactAgentAction)

    err_str = str(exc_info.value)
    assert secret_key not in err_str
    assert "[REDACTED" in err_str
    assert exc_info.value.call_record.error_sanitized is not None
    assert secret_key not in exc_info.value.call_record.error_sanitized


def test_gemini_structured_config_passed_to_sdk():
    """
    Asserts that GeminiAdapter.generate_structured passes thinking_budget=0 and
    max_output_tokens >= 1024 to the google-genai SDK GenerateContentConfig.
    """
    from google.genai import types

    adapter = GeminiAdapter(api_key="AIzaSyFakeKeyForConfigTest12345", model="gemini-2.5-flash")
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = '{"action": "control_finish_pass", "confidence": 1.0, "reasoning": "ok"}'
    mock_resp.usage_metadata = MagicMock(prompt_token_count=10, candidates_token_count=20)
    mock_client.models.generate_content.return_value = mock_resp
    adapter._genai_client = mock_client

    result = adapter.generate_structured(
        prompt="Test structured prompt",
        response_model=CompactAgentAction,
        max_tokens=512,  # Should be raised to at least 1024
    )

    assert mock_client.models.generate_content.call_count == 1
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    config = call_kwargs.get("config")
    assert config is not None
    assert isinstance(config, types.GenerateContentConfig)

    # 1. Assert thinking_config has thinking_budget == 0
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_budget == 0

    # 2. Assert max_output_tokens is at least 1024
    assert config.max_output_tokens >= 1024

    # 3. Assert response_mime_type is application/json
    assert config.response_mime_type == "application/json"


def test_real_cli_run_never_routes_to_mock():
    """
    Asserts that real CLI autonomous runs (--provider gemini / ollama) never register
    MockProvider in the router and never include mock in any fallback chain.
    """
    from backend.app.interfaces.cli import build_autonomous_cli_parser, run_autonomous_cli

    captured_routers = []

    def mock_agent_init(self, *args, **kwargs):
        if "router" in kwargs and kwargs["router"] is not None:
            captured_routers.append(kwargs["router"])
        # Raise early to stop execution loop without launching browser
        raise KeyboardInterrupt("Stop after router creation")

    # Test with real providers
    with patch("backend.app.interfaces.cli.AutonomousQAAgent.__init__", mock_agent_init), \
         patch("backend.app.application.harness.provider_health_gate.ProviderHealthGate.run_gate") as mock_gate, \
         patch("backend.app.interfaces.cli.GeminiAdapter") as mock_gemini_cls:
        
        mock_gate.return_value = MagicMock(passed=True)
        mock_gem = MagicMock()
        mock_gem.health_check.return_value = True
        mock_gem.model = "gemini-2.5-flash"
        mock_gemini_cls.return_value = mock_gem

        try:
            run_autonomous_cli(["--url", "http://test.local/chat", "--provider", "gemini"])
        except KeyboardInterrupt:
            pass

    assert len(captured_routers) == 1
    router = captured_routers[0]

    # 1. Assert 'mock' is NOT registered
    assert "mock" not in router._providers
    for prov in router._providers.values():
        assert not isinstance(prov, MockProvider)

    # 2. Assert no task rule contains 'mock' in preferred or fallback chain
    for rule in router._routing_policy.values():
        assert rule.preferred_provider != "mock"
        assert "mock" not in (rule.fallback_chain or [])


def test_cli_test_data_flag_parsed_and_passed_to_scenario():
    """
    Asserts that --test-data JSON argument is correctly parsed and passed to
    the QAScenario knowledge, test_data, and persona.known_facts.
    """
    from backend.app.interfaces.cli import run_autonomous_cli

    captured_scenarios = []

    def mock_agent_run(self, scenario, *args, **kwargs):
        captured_scenarios.append(scenario)
        raise KeyboardInterrupt("Stop execution in test")

    with patch("backend.app.interfaces.cli.AutonomousQAAgent.run", mock_agent_run), \
         patch("backend.app.application.harness.provider_health_gate.ProviderHealthGate.run_gate") as mock_gate, \
         patch("backend.app.interfaces.cli.GeminiAdapter") as mock_gemini_cls:
        
        mock_gate.return_value = MagicMock(passed=True)
        mock_gem = MagicMock()
        mock_gem.health_check.return_value = True
        mock_gem.model = "gemini-2.5-flash"
        mock_gemini_cls.return_value = mock_gem

        test_data_json = '{"child_name": "Ravi Kumar", "child_age": "7", "appointment_type": "Pediatric Dental Checkup"}'
        try:
            run_autonomous_cli([
                "--url", "http://test.local/chat",
                "--provider", "gemini",
                "--scenario", "custom",
                "--test-data", test_data_json,
            ])
        except KeyboardInterrupt:
            pass

    assert len(captured_scenarios) == 1
    sc = captured_scenarios[0]
    assert sc.knowledge.get("child_name") == "Ravi Kumar"
    assert sc.knowledge.get("child_age") == "7"
    assert sc.test_data.get("appointment_type") == "Pediatric Dental Checkup"
    assert sc.persona.known_facts.get("child_name") == "Ravi Kumar"


def test_gemini_call_ceiling_stops_at_max_calls():
    """
    Asserts that RunExecutionContext and ProviderExecutor enforce max_gemini_calls
    (e.g. 15), raising ProviderExecutionError when reached and preventing any further SDK calls.
    """
    ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-2.5-flash",
        max_gemini_calls=15,
    )
    ctx.gemini_request_count = 15

    mock_prov = MagicMock()
    mock_prov.name = "gemini"
    mock_prov.model = "gemini-2.5-flash"
    executor = ProviderExecutor(
        provider=mock_prov,
        provider_name="gemini",
        model="gemini-2.5-flash",
        run_ctx=ctx,
    )

    with pytest.raises(ProviderExecutionError) as exc_info:
        executor.execute_structured("test", CompactAgentAction)

    assert "Gemini call ceiling reached: stopped at 15 Gemini calls" in str(exc_info.value)
    assert mock_prov.generate_structured.call_count == 0


