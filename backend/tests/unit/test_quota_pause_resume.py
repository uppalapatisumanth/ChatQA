from unittest.mock import MagicMock

from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
)
from backend.app.application.harness.run_execution_context import RunExecutionContext
from backend.app.domain.models.agent_state import StopCondition
from backend.app.domain.models.navigation import (
    ChatbotReadinessAssessment,
    ChatbotReadinessStatus,
    PageState,
    UIElementCandidate,
)
from backend.app.domain.models.provider_policy import ExecutionMode
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.router import ModelRouter, PrivacyMode, TaskType


class _StubLocalOllama(OllamaAdapter):
    def __init__(self, model: str = "qwen2.5:3b"):
        super().__init__(model=model, timeout_seconds=180.0)
        self.calls = 0

    def health_check(self) -> bool:
        return True

    def generate_structured(self, prompt, response_model, system_prompt=None, temperature=0.0, **kwargs):
        self.calls += 1
        if response_model is CompactAgentAction:
            return CompactAgentAction(
                action="control_finish_pass",
                reason="Continued and finished with local Ollama.",
                confidence=0.95,
            )
        raise AssertionError(f"Unexpected model: {response_model}")


class _StubGemini(GeminiAdapter):
    def __init__(self, model: str = "gemini-3.1-flash-lite", api_key: str = "fake-key"):
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = 30.0
        self.default_temperature = 0.0
        self.request_count = 0
        self.telemetry = []
        self._genai_client = None
        self.calls = 0

    def health_check(self) -> bool:
        return True

    def generate_structured(self, prompt, response_model, system_prompt=None, temperature=0.0, **kwargs):
        self.calls += 1
        if response_model is CompactAgentAction:
            return CompactAgentAction(
                action="control_finish_pass",
                reason="Resumed with new Gemini model/key.",
                confidence=0.95,
            )
        raise AssertionError(f"Unexpected model: {response_model}")


def _make_fake_browser_deps():
    fake_pw = MagicMock()
    fake_pw.is_cdp_attached = False
    fake_pw.capture_screenshot.return_value = b""
    fake_pw.detect_antibot_challenge.return_value = None
    fake_pw.get_console_errors.return_value = []
    fake_pw.get_network_errors.return_value = []

    fake_obs = MagicMock()
    fake_obs.observe.return_value = PageState(
        url="http://test.local/chat",
        title="Demo Chat",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[
            UIElementCandidate(id="cand-1", tag_name="input", placeholder="Type something...", selector_hint="#chat-input"),
        ],
    )

    fake_readiness = MagicMock()
    fake_readiness.assess_readiness.return_value = ChatbotReadinessAssessment(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        has_input_mechanism=True,
        has_message_container=True,
        reason="Chat open",
    )

    fake_overlay = MagicMock()
    fake_overlay.detect_blocking_overlay.return_value = None
    return fake_pw, fake_obs, fake_readiness, fake_overlay


def test_01_quota_ceiling_pauses_and_resumes_with_local_ollama(tmp_path):
    """
    When Gemini hits max_gemini_calls and on_quota_exhausted returns
    {'action': 'switch_local'}, the agent pauses, switches RunExecutionContext
    to LOCAL_FALLBACK + ModelRouter to PrivacyMode.LOCAL_ONLY (removing Gemini),
    and resumes the exact same run using the local Ollama provider.
    """
    gemini_stub = _StubGemini(model="gemini-3.1-flash-lite")
    local_stub = _StubLocalOllama(model="qwen2.5:3b")

    router = ModelRouter(
        privacy_mode=PrivacyMode.MIXED,
        execution_mode=ExecutionMode.GEMINI_CERTIFIED,
        default_provider=gemini_stub,
    )
    router.register_provider("gemini", gemini_stub)
    router.register_provider("gemini_fast", gemini_stub)
    router.register_provider("gemini_strong", gemini_stub)
    for tt in TaskType:
        router.set_task_rule(tt, preferred_provider="gemini_fast", fallback_chain=[])

    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-3.1-flash-lite",
        allow_local_fallback=False,
        max_gemini_calls=1,
    )
    run_ctx.gemini_request_count = 1  # Already at ceiling before Step 1

    pause_payloads = []
    events = []

    def _on_quota(info):
        pause_payloads.append(info)
        return {"action": "switch_local", "model": "qwen2.5:3b", "provider": local_stub}

    fake_pw, fake_obs, fake_readiness, fake_overlay = _make_fake_browser_deps()
    agent = AutonomousQAAgent(
        provider=gemini_stub,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=fake_readiness,
        overlay_handler=fake_overlay,
        router=router,
        evidence_dir=str(tmp_path),
        on_quota_exhausted=_on_quota,
        on_event=events.append,
    )
    scenario = QAScenario(
        id="scenario-quota-pause-local",
        persona=Persona(id="p1", name="Tester", tone="neutral"),
        goal="Verify quota pause switches cleanly to local Ollama",
        requirements_text=[],
        max_actions=3,
        wall_clock_timeout_seconds=60,
    )

    result = agent.run(scenario=scenario, target_url="http://test.local/chat", headless=True, run_ctx=run_ctx)

    assert len(pause_payloads) == 1
    assert pause_payloads[0]["step"] == 1
    assert run_ctx.fallback_occurred is True
    assert run_ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK
    assert router.privacy_mode == PrivacyMode.LOCAL_ONLY
    assert "gemini" not in router._providers
    assert local_stub.calls >= 1
    assert gemini_stub.calls == 0
    assert result.stop_condition != StopCondition.SAFETY_CAP_REACHED
    event_types = [e["type"] for e in events]
    assert "quota_paused" in event_types
    assert "engine_switched" in event_types


def test_02_quota_ceiling_stop_decision_stops_cleanly(tmp_path):
    """If the tester chooses 'stop' on quota exhaustion, the run halts with SAFETY_CAP_REACHED."""
    gemini_stub = _StubGemini(model="gemini-3.1-flash-lite")
    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-3.1-flash-lite",
        allow_local_fallback=False,
        max_gemini_calls=1,
    )
    run_ctx.gemini_request_count = 1

    fake_pw, fake_obs, fake_readiness, fake_overlay = _make_fake_browser_deps()
    agent = AutonomousQAAgent(
        provider=gemini_stub,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=fake_readiness,
        overlay_handler=fake_overlay,
        evidence_dir=str(tmp_path),
        on_quota_exhausted=lambda info: {"action": "stop"},
    )
    scenario = QAScenario(
        id="scenario-quota-stop",
        persona=Persona(id="p1", name="Tester", tone="neutral"),
        goal="Verify stop decision halts run",
        requirements_text=[],
        max_actions=3,
        wall_clock_timeout_seconds=60,
    )

    result = agent.run(scenario=scenario, target_url="http://test.local/chat", headless=True, run_ctx=run_ctx)
    assert result.stop_condition == StopCondition.SAFETY_CAP_REACHED
    assert gemini_stub.calls == 0


def test_03_quota_switch_api_key_resumes_and_redacts_secret(tmp_path):
    """Switching API key + Gemini model in-memory redacts the secret and resumes."""
    old_gemini = _StubGemini(model="gemini-3.1-flash-lite")
    new_gemini = _StubGemini(model="gemini-3.5-flash", api_key="AQ.test_secret_key_999")

    router = ModelRouter(
        privacy_mode=PrivacyMode.MIXED,
        execution_mode=ExecutionMode.GEMINI_CERTIFIED,
        default_provider=old_gemini,
    )
    router.register_provider("gemini", old_gemini)
    router.register_provider("gemini_fast", old_gemini)
    router.register_provider("gemini_strong", old_gemini)
    for tt in TaskType:
        router.set_task_rule(tt, preferred_provider="gemini_fast", fallback_chain=[])

    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-3.1-flash-lite",
        allow_local_fallback=False,
        max_gemini_calls=1,
    )
    run_ctx.gemini_request_count = 1

    fake_pw, fake_obs, fake_readiness, fake_overlay = _make_fake_browser_deps()
    agent = AutonomousQAAgent(
        provider=old_gemini,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=fake_readiness,
        overlay_handler=fake_overlay,
        router=router,
        evidence_dir=str(tmp_path),
        on_quota_exhausted=lambda info: {
            "action": "switch_api_key",
            "api_key": "AQ.test_secret_key_999",
            "model": "gemini-3.5-flash",
            "max_gemini_calls": 5,
            "provider": new_gemini,
        },
    )
    scenario = QAScenario(
        id="scenario-quota-key-switch",
        persona=Persona(id="p1", name="Tester", tone="neutral"),
        goal="Verify switching API key resumes run",
        requirements_text=[],
        max_actions=3,
        wall_clock_timeout_seconds=60,
    )

    result = agent.run(scenario=scenario, target_url="http://test.local/chat", headless=True, run_ctx=run_ctx)
    assert run_ctx.configured_model == "gemini-3.5-flash"
    assert "AQ.test_secret_key_999" in run_ctx.secrets_to_redact
    assert run_ctx.max_gemini_calls == 6
    assert new_gemini.calls >= 1
    assert old_gemini.calls == 0
    assert result.stop_condition != StopCondition.SAFETY_CAP_REACHED


def test_04_mixed_engine_label_formatting():
    ctx = RunExecutionContext(configured_provider="gemini", configured_model="gemini-3.1-flash-lite", allow_local_fallback=True)
    assert ctx.get_mixed_engine_label(total_steps=5) == "Gemini (gemini-3.1-flash-lite)"
    ctx.switch_to_fallback(reason="quota", step=7)
    assert ctx.get_mixed_engine_label(total_steps=10) == "Steps 1-6 Gemini · Steps 7-10 Local (not certified)"
