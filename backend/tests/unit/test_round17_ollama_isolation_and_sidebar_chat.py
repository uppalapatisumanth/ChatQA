from pathlib import Path
from unittest.mock import MagicMock

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    RequirementInterpretationResult,
    StopCondition,
    StructuredRequirement,
)
from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.router import (
    BlockedAIProviderError,
    ModelRouter,
    PrivacyMode,
    TaskType,
)
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.interfaces import cli as cli_mod

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
SIDEBAR_FIXTURE = FIXTURES_DIR / "fixture_sidebar_chat_app.html"


class _StubOllamaAdapter(OllamaAdapter):
    """Offline OllamaAdapter subclass that records calls without hitting any server."""

    def __init__(self, model: str = "qwen2.5-coder:7b", timeout_seconds: float = 120.0):
        super().__init__(model=model, timeout_seconds=timeout_seconds)
        self.recorded_tasks: list[str] = []

    def health_check(self) -> bool:
        return True

    def generate_structured(self, prompt: str, response_model, system_prompt=None, temperature=0.0, **kwargs):
        self.recorded_tasks.append(getattr(response_model, "__name__", str(response_model)))
        if response_model is RequirementInterpretationResult:
            return RequirementInterpretationResult(
                requirements=[
                    StructuredRequirement(
                        requirement_id="REQ-1",
                        requirement_text="Collect required details",
                        required_facts=[],
                        procedural_obligations=[],
                        requires_summary_review=False,
                        requires_explicit_confirmation=False,
                        confidence=0.9,
                        ambiguity="Required details are not explicitly enumerated.",
                    )
                ]
            )
        raise AssertionError(f"Unexpected structured call in stub: {response_model}")


def test_01_cli_provider_ollama_never_calls_gemini_and_reports_non_mock(
    monkeypatch, tmp_path, capsys
):
    """
    Bug 1: --provider ollama must never instantiate or call GeminiAdapter
    (even when GEMINI_API_KEY is configured in env), must route every TaskType
    including REQUIREMENT_EXTRACTION strictly to Ollama with PrivacyMode.LOCAL_ONLY,
    and must NOT report Mock Run: True / provider: MOCK.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakeIsolationCheckKey00000000")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-fake-isolation-check")

    gemini_calls = []

    class _ForbiddenGeminiAdapter:
        def __init__(self, *args, **kwargs):
            gemini_calls.append(("init", args, kwargs))
            raise AssertionError("GeminiAdapter must NEVER be instantiated when --provider ollama")

    class _ForbiddenOpenRouterAdapter:
        def __init__(self, *args, **kwargs):
            raise AssertionError("OpenRouterAdapter must NEVER be instantiated when --provider ollama")

    created_ollamas: list[_StubOllamaAdapter] = []

    def _make_stub_ollama(model: str = "qwen2.5-coder:7b", timeout_seconds: float = 120.0):
        inst = _StubOllamaAdapter(model=model, timeout_seconds=timeout_seconds)
        created_ollamas.append(inst)
        return inst

    captured_agent_router: list[ModelRouter] = []
    captured_run_ctx = []
    real_agent_init = AutonomousQAAgent.__init__
    real_agent_run = AutonomousQAAgent.run

    def _patched_agent_init(self, *args, **kwargs):
        kwargs["evidence_dir"] = str(tmp_path)
        real_agent_init(self, *args, **kwargs)
        captured_agent_router.append(self.router)

    def _patched_agent_run(self, *args, **kwargs):
        captured_run_ctx.append(kwargs.get("run_ctx"))
        return real_agent_run(self, *args, **kwargs)

    monkeypatch.setattr(cli_mod, "GeminiAdapter", _ForbiddenGeminiAdapter)
    monkeypatch.setattr(cli_mod, "OpenRouterAdapter", _ForbiddenOpenRouterAdapter)
    monkeypatch.setattr(cli_mod, "OllamaAdapter", _make_stub_ollama)
    monkeypatch.setattr(AutonomousQAAgent, "__init__", _patched_agent_init)
    monkeypatch.setattr(AutonomousQAAgent, "run", _patched_agent_run)

    exit_code = cli_mod.run_autonomous_cli(
        [
            "--url",
            "http://test.local/chat",
            "--provider",
            "ollama",
            "--model",
            "qwen2.5-coder:7b",
            "--scenario",
            "custom",
            "--requirements",
            "Collect required details",
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 1  # NEEDS_HUMAN early halt (non-PASS)
    assert gemini_calls == [], f"Gemini was touched during --provider ollama: {gemini_calls}"
    assert len(created_ollamas) >= 1
    assert "RequirementInterpretationResult" in created_ollamas[0].recorded_tasks

    assert len(captured_agent_router) == 1
    router = captured_agent_router[0]
    assert router.privacy_mode == PrivacyMode.LOCAL_ONLY
    assert "gemini" not in router._providers
    assert "gemini_fast" not in router._providers
    assert "gemini_strong" not in router._providers
    for task_type in TaskType:
        resolved = router.get_provider_for_task(task=task_type)
        assert isinstance(resolved, OllamaAdapter), (
            f"Expected OllamaAdapter for {task_type}, got {type(resolved).__name__}"
        )
    with pytest.raises(BlockedAIProviderError):
        router.get_provider_for_task(
            task=TaskType.REQUIREMENT_EXTRACTION,
            preferred_provider="gemini",
        )

    assert len(captured_run_ctx) == 1
    run_ctx = captured_run_ctx[0]
    assert run_ctx.configured_provider == "ollama"
    assert run_ctx.gemini_request_count == 0
    assert run_ctx.ollama_request_count == 1

    assert "Mock Run          : False" in out
    assert "provider: MOCK (not a real model)" not in out
    assert "Provider Used     : _StubOllamaAdapter / qwen2.5-coder:7b" in out
    assert "Total Gemini Requests: 0" in out


def test_02_ambiguous_requirement_early_halt_preserves_non_mock_ollama_provider(tmp_path):
    """
    Bug 1b: Ambiguous-requirement early halt in AutonomousQAAgent.run() must
    report is_mock=False for real providers like OllamaAdapter (not default True).
    """
    provider = _StubOllamaAdapter(model="qwen2.5-coder:7b")
    router = ModelRouter(privacy_mode=PrivacyMode.LOCAL_ONLY, default_provider=provider)
    router.register_provider("ollama_fast", provider)
    router.register_provider("ollama", provider)
    router.set_task_rule(TaskType.REQUIREMENT_EXTRACTION, preferred_provider="ollama_fast", fallback_chain=[])

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
        readiness_detector=MagicMock(),
        overlay_handler=MagicMock(),
        router=router,
        evidence_dir=str(tmp_path),
    )
    scenario = QAScenario(
        id="scenario-ambig-ollama",
        persona=Persona(id="p1", name="Test User", tone="neutral"),
        goal="Book appointment",
        requirements_text=["Collect required details"],
        max_actions=5,
        wall_clock_timeout_seconds=30,
    )

    result = agent.run(scenario=scenario, target_url="http://test.local/chat", headless=True)
    assert result.stop_condition == StopCondition.NEEDS_HUMAN
    assert result.is_mock is False
    assert result.provider == "_StubOllamaAdapter"
    assert result.model == "qwen2.5-coder:7b"
    assert result.provider_verified is False


def test_03_page_context_prioritizes_form_and_chat_inputs_over_sidebar_nav(tmp_path):
    """
    Bug 2: On a sidebar-navigation app with >8 interactive elements, PageObserver
    marks sidebar elements is_in_nav=True and _build_page_context prioritizes
    form inputs, chat input, quick-reply buttons, and Start/Send buttons over
    sidebar nav links. Compact pages (<=8 elements) keep exact DOM order.
    """
    agent = AutonomousQAAgent(
        provider=_StubOllamaAdapter(),
        playwright_adapter=MagicMock(),
        page_observer=PageObserver(),
        readiness_detector=MagicMock(),
        overlay_handler=MagicMock(),
        evidence_dir=str(tmp_path),
    )

    # 1. Compact widget (<= 8 elements): exact original order preserved
    compact_elems = [
        UIElementCandidate(id="cand-1", tag_name="a", text="Built with Demo", selector_hint="[data-chatqa-id='cand-1']"),
        UIElementCandidate(id="cand-2", tag_name="textarea", placeholder="Message AI Assistant...", selector_hint="[data-chatqa-id='cand-2']"),
        UIElementCandidate(id="cand-3", tag_name="button", text="Send", selector_hint="[data-chatqa-id='cand-3']"),
        UIElementCandidate(id="cand-4", tag_name="a", text="Privacy", selector_hint="[data-chatqa-id='cand-4']"),
    ]
    selected_compact = agent._select_prompt_interactive_elements(compact_elems)
    assert [e.id for e in selected_compact] == ["cand-1", "cand-2", "cand-3", "cand-4"]

    # 2. Full sidebar app fixture (pre-chat form + active chat)
    adapter = PlaywrightAdapter()
    observer = PageObserver()
    try:
        adapter.start(headless=True)
        adapter.navigate(SIDEBAR_FIXTURE.as_uri())

        prechat_state = observer.observe(adapter._page)
        assert len(prechat_state.interactive_elements) > 8
        nav_elems = [e for e in prechat_state.interactive_elements if e.is_in_nav]
        assert len(nav_elems) >= 8, f"Expected sidebar nav elements flagged is_in_nav, got {len(nav_elems)}"

        prechat_ctx = agent._build_page_context(prechat_state)
        assert "#practice-phone" in prechat_ctx
        assert "#patient-phone" in prechat_ctx
        assert "Start Chat" in prechat_ctx
        assert "Scenario Builder" not in prechat_ctx

        # Open chat session
        adapter._page.click("#start-chat-btn")
        adapter._page.wait_for_selector("#chat-input", state="visible", timeout=5000)

        chat_state = observer.observe(adapter._page)
        assert len(chat_state.interactive_elements) > 8
        chat_ctx = agent._build_page_context(chat_state)
        assert "Type something..." in chat_ctx
        assert "Current patient" in chat_ctx
        assert "New patient" in chat_ctx
        assert "Send" in chat_ctx
        assert "Scenario Builder" not in chat_ctx
    finally:
        adapter.stop()


@pytest.mark.parametrize(
    "query_suffix",
    [
        "?open=1",          # LiveKit-style data-lk-message-origin="remote"/"local" + hover opacity-0 timestamps
        "?open=1&plain=1",  # Plain utility-class <div>s with NO semantic message/bot/bubble classes
    ],
    ids=["livekit_remote_origin", "plain_tailwind_divs"],
)
def test_04_observe_response_excludes_sidebar_header_and_footer_chrome(query_suffix):
    """
    Bug 3: observe_response() must return ONLY bot chat messages and exclude
    left sidebar navigation, top header bar, invisible hover timestamps, and
    bottom session/END CHAT controls — both for data-lk-message-origin UIs and
    for plain utility-class <div> chat UIs without semantic message classes.
    """
    chrome_leak_markers = [
        "Demo Platform",
        "Dashboard",
        "Simulator",
        "Live calls",
        "Scenario Builder",
        "demo-admin",
        "Chatbot Console",
        "Session ID",
        "END CHAT",
        "12:05 PM",
    ]

    adapter = PlaywrightAdapter()
    observer = PageObserver()
    try:
        adapter.start(headless=True)
        adapter.navigate(f"{SIDEBAR_FIXTURE.as_uri()}{query_suffix}")
        adapter._page.wait_for_selector("#chat-input", state="visible", timeout=5000)

        # 1. Observe initial bot greeting
        greeting = adapter.observe_response(timeout_seconds=3.0)
        assert greeting.is_complete, f"Greeting observation failed: {greeting.error}"
        assert "Welcome to Demo Clinic. Is this for a current patient or a new patient?" in greeting.text
        for bad in chrome_leak_markers:
            assert bad not in greeting.text, (
                f"Chrome leak '{bad}' found in greeting text ({query_suffix}): {greeting.text!r}"
            )

        # 2. Send a user reply and observe the follow-up bot message
        page_state = observer.observe(adapter._page)
        adapter.send_message("New patient", page_state=page_state)

        reply = adapter.observe_response(timeout_seconds=3.0)
        assert reply.is_complete, f"Follow-up observation failed: {reply.error}"
        assert "Thanks! What is the patient full name and date of birth?" in reply.text
        assert "New patient" not in reply.text
        for bad in chrome_leak_markers:
            assert bad not in reply.text, (
                f"Chrome leak '{bad}' found in reply text ({query_suffix}): {reply.text!r}"
            )
    finally:
        adapter.stop()


def test_05_ollama_run_with_max_gemini_calls_zero_executes_step_loop(tmp_path):
    """
    Bug 1c: An Ollama run with max_gemini_calls=0 (defense-in-depth zero-Gemini
    guard) must still execute its autonomous step loop instead of aborting on
    Step 1 with SAFETY_CAP_REACHED ('Gemini call ceiling reached: stopped at 0').
    """
    from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction
    from backend.app.application.harness.run_execution_context import RunExecutionContext
    from backend.app.domain.models.navigation import (
        ChatbotReadinessAssessment,
        ChatbotReadinessStatus,
    )
    from backend.app.domain.models.provider_policy import ExecutionMode

    class _StepStubOllama(OllamaAdapter):
        def __init__(self):
            super().__init__(model="qwen2.5:3b", timeout_seconds=30.0)
            self.step_calls = 0

        def health_check(self) -> bool:
            return True

        def generate_structured(self, prompt: str, response_model, system_prompt=None, temperature=0.0, **kwargs):
            if response_model is CompactAgentAction:
                self.step_calls += 1
                return CompactAgentAction(
                    action="control_finish_pass",
                    reason="Verified local Ollama executed Step 1 cleanly.",
                    confidence=0.95,
                )
            raise AssertionError(f"Unexpected model: {response_model}")

    provider = _StepStubOllama()
    router = ModelRouter(
        privacy_mode=PrivacyMode.LOCAL_ONLY,
        execution_mode=ExecutionMode.LOCAL_FALLBACK,
        default_provider=provider,
    )
    router.register_provider("ollama_fast", provider)
    router.register_provider("ollama", provider)
    for t in TaskType:
        router.set_task_rule(t, preferred_provider="ollama_fast", fallback_chain=[])

    run_ctx = RunExecutionContext(
        configured_provider="ollama",
        configured_model="qwen2.5:3b",
        allow_local_fallback=True,
        max_gemini_calls=0,
    )
    run_ctx.execution_mode = ExecutionMode.LOCAL_FALLBACK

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

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=fake_readiness,
        overlay_handler=fake_overlay,
        router=router,
        evidence_dir=str(tmp_path),
    )
    scenario = QAScenario(
        id="scenario-ollama-loop",
        persona=Persona(id="p1", name="Test User", tone="neutral"),
        goal="Verify step loop executes under Ollama",
        requirements_text=[],
        max_actions=3,
        wall_clock_timeout_seconds=30,
    )

    result = agent.run(
        scenario=scenario,
        target_url="http://test.local/chat",
        headless=True,
        run_ctx=run_ctx,
    )
    assert result.stop_condition != StopCondition.SAFETY_CAP_REACHED, (
        f"Ollama run aborted prematurely: {result.stop_reason}"
    )
    assert provider.step_calls >= 1, "Ollama step LLM was never invoked!"
    assert run_ctx.gemini_request_count == 0
    assert result.is_mock is False


def test_06_gemini_run_ctx_passed_into_run_executes_step_loop_without_unbound_local(tmp_path):
    """
    Passing an explicit RunExecutionContext(configured_provider='gemini') into
    agent.run(..., run_ctx=run_ctx) must evaluate the step-level Gemini ceiling
    check against module-level ExecutionMode without UnboundLocalError.
    """
    from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction
    from backend.app.application.harness.run_execution_context import RunExecutionContext
    from backend.app.domain.models.navigation import (
        ChatbotReadinessAssessment,
        ChatbotReadinessStatus,
    )

    class _StubGeminiStepProvider(OllamaAdapter):
        def __init__(self):
            super().__init__(model="gemini-2.5-flash", timeout_seconds=30.0)
            self.step_calls = 0

        def health_check(self) -> bool:
            return True

        def generate_structured(self, prompt: str, response_model, system_prompt=None, temperature=0.0, **kwargs):
            if response_model is CompactAgentAction:
                self.step_calls += 1
                return CompactAgentAction(
                    action="control_finish_pass",
                    reason="Step loop reached cleanly with explicit Gemini run_ctx.",
                    confidence=0.95,
                )
            raise AssertionError(f"Unexpected model: {response_model}")

    provider = _StubGeminiStepProvider()
    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-2.5-flash",
        allow_local_fallback=False,
        max_gemini_calls=15,
    )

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

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=fake_readiness,
        overlay_handler=fake_overlay,
        evidence_dir=str(tmp_path),
    )
    scenario = QAScenario(
        id="scenario-gemini-run-ctx",
        persona=Persona(id="p1", name="Test User", tone="neutral"),
        goal="Verify explicit Gemini run_ctx executes step loop without UnboundLocalError",
        requirements_text=[],
        max_actions=3,
        wall_clock_timeout_seconds=30,
    )

    result = agent.run(
        scenario=scenario,
        target_url="http://test.local/chat",
        headless=True,
        run_ctx=run_ctx,
    )
    assert provider.step_calls >= 1
    assert result.stop_condition != StopCondition.SAFETY_CAP_REACHED


def test_07_alternative_choice_status_question_accepts_canonical_choice_and_guides_retry(tmp_path):
    """
    When the chatbot asks an 'A or B' status choice question (e.g. 'Is this for a
    current patient or a new patient?') matching an undisclosed tracked fact
    (patient_type='New patient'):
      1. If a local model classifies question_type='boolean_status' (with
         requested_fact_key=None) and proposes 'Is this for a new patient?', the
         guard rejects it citing canonical 'New patient' (NOT 'Yes'/'No'), and
         accepts 'New patient' on retry.
      2. If a local model proposes 'New patient' but mislabels
         requested_fact_key='child_name', the guard resolves it to 'patient_type'
         and accepts 'New patient'.
    """
    from backend.app.domain.models.agent_state import (
        AgentAction,
        AgentActionType,
        AgentState,
        ChatTurn,
        FactStatus,
        SemanticChatbotRequest,
    )

    agent = AutonomousQAAgent(
        provider=_StubOllamaAdapter(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
        readiness_detector=MagicMock(),
        overlay_handler=MagicMock(),
        evidence_dir=str(tmp_path),
    )
    state = AgentState(
        execution_id="exec-choice-status",
        goal="Book new patient appointment",
    )
    state.qa_memory.tracked_facts["patient_type"] = FactStatus(
        key="patient_type", value="New patient", disclosed=False
    )
    state.qa_memory.tracked_facts["child_name"] = FactStatus(
        key="child_name", value="Ravi Kumar", disclosed=False
    )
    state.conversation_history.append(
        ChatTurn(
            turn_id=1,
            actor="CHATBOT",
            message="I don't see this phone number on file. Is this for a current patient or a new patient?",
            timestamp="2026-11-20T09:06:31Z",
        )
    )

    # Case 1a: qwen2.5:3b classifies as boolean_status (requested_fact_key=None) and echoes question
    bad_bool_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Is this for a new patient?",
        semantic_request=SemanticChatbotRequest(
            question_type="boolean_status",
            requested_fact_key=None,
            explanation="The chatbot is asking if the current message is for a current patient or a new patient.",
        ),
    )
    ok1, res1, key1 = agent._validate_proposed_action(bad_bool_action, state)
    assert ok1 is False
    assert key1 == "patient_type"
    assert res1.canonical_value == "New patient"
    assert "New patient" in res1.valid_candidates

    # Case 1b: qwen2.5:3b proposes 'New patient' under boolean_status -> ACCEPTED
    good_bool_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="New patient",
        semantic_request=SemanticChatbotRequest(
            question_type="boolean_status",
            requested_fact_key=None,
            explanation="Answering whether current or new patient.",
        ),
    )
    ok2, res2, key2 = agent._validate_proposed_action(good_bool_action, state)
    assert ok2 is True
    assert key2 == "patient_type"
    assert res2.is_valid is True

    # Case 2: qwen2.5-coder:1.5b proposes 'New patient' but mislabels requested_fact_key='child_name' -> ACCEPTED as patient_type
    mislabeled_key_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="New patient",
        semantic_request=SemanticChatbotRequest(
            question_type="scalar",
            requested_fact_key="child_name",
            explanation="Providing patient type.",
        ),
    )
    ok3, res3, key3 = agent._validate_proposed_action(mislabeled_key_action, state)
    assert ok3 is True
    assert key3 == "patient_type"
    assert res3.is_valid is True


def test_08_gemini_adapter_omits_thinking_budget_zero_on_gemini_3_and_lite_models(monkeypatch):
    """
    Gemini 3.x and Flash-Lite models reject ThinkingConfig(thinking_budget=0)
    with HTTP 400 INVALID_ARGUMENT. Verify GeminiAdapter only attaches
    thinking_budget=0 for non-lite Gemini 2.5 models (preserving 2.5 behavior)
    and omits it for Gemini 3.x / Lite models.
    """
    from pydantic import BaseModel
    from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter

    class _DummyResp(BaseModel):
        status: str

    captured_configs = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_configs.append((model, config))
            resp = MagicMock()
            resp.text = '{"status": "ok"}'
            resp.usage_metadata = None
            return resp

    class _FakeClient:
        def __init__(self):
            self.models = _FakeModels()

    monkeypatch.setenv("CHATQA_LLM_CACHE", "off")

    ad_35_lite = GeminiAdapter(api_key="fake-key", model="gemini-3.5-flash-lite")
    ad_35_lite._genai_client = _FakeClient()
    ad_35_lite._wait_for_pacing = lambda: None
    ad_35_lite._record_ledger_attempt = lambda: None
    res_lite = ad_35_lite.generate_structured("ping", _DummyResp)
    assert res_lite.status == "ok"
    assert getattr(captured_configs[-1][1], "thinking_config", None) is None

    ad_25 = GeminiAdapter(api_key="fake-key", model="gemini-2.5-flash")
    ad_25._genai_client = _FakeClient()
    ad_25._wait_for_pacing = lambda: None
    ad_25._record_ledger_attempt = lambda: None
    res_25 = ad_25.generate_structured("ping", _DummyResp)
    assert res_25.status == "ok"
    assert getattr(captured_configs[-1][1], "thinking_config", None) is not None
    assert captured_configs[-1][1].thinking_config.thinking_budget == 0


def test_09_field_readback_confirmation_and_browser_click_label_resolution(tmp_path):
    """
    1. When the LLM chooses BROWSER_CLICK on a candidate ID (e.g. 'cand-11' with
       label 'New patient'), _validate_proposed_action resolves 'cand-11' to its
       visible button text ('New patient') and approves it on the first attempt.
    2. When the chatbot asks a mid-conversation field readback confirmation of an
       already-disclosed fact (e.g. 'May 15th, 2019. Is that right?' after
       date_of_birth='2019-05-15' was disclosed), saying 'Yes' is approved
       without triggering PREMATURE_CONFIRMATION, while non-readback premature
       confirmations remain blocked.
    """
    from backend.app.domain.models.agent_state import (
        AgentAction,
        AgentActionType,
        AgentState,
        ChatTurn,
        FactStatus,
        SemanticChatbotRequest,
    )

    agent = AutonomousQAAgent(
        provider=_StubOllamaAdapter(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
        readiness_detector=MagicMock(),
        overlay_handler=MagicMock(),
        evidence_dir=str(tmp_path),
    )
    state = AgentState(execution_id="exec-readback", goal="Book appointment")
    for k, v in [
        ("patient_type", "New patient"),
        ("child_name", "Ravi Kumar"),
        ("date_of_birth", "2019-05-15"),
        ("guardian_name", "Rahul Sharma"),
    ]:
        state.qa_memory.tracked_facts[k] = FactStatus(key=k, value=v, disclosed=False)

    page_state = PageState(
        url="http://test.local/chat",
        title="Chat",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[
            UIElementCandidate(id="cand-10", tag_name="button", text="Current patient", selector_hint="[data-chatqa-id='cand-10']"),
            UIElementCandidate(id="cand-11", tag_name="button", text="New patient", selector_hint="[data-chatqa-id='cand-11']"),
        ],
    )
    state.conversation_history.append(
        ChatTurn(
            turn_id=1,
            actor="CHATBOT",
            message="I don't see this phone number on file. Is this for a current patient or a new patient?",
            timestamp="",
        )
    )

    # 1. BROWSER_CLICK on cand-11 ('New patient') passes on Attempt 1
    click_action = AgentAction(
        action_type=AgentActionType.BROWSER_CLICK,
        target_hint="cand-11",
        semantic_request=SemanticChatbotRequest(
            question_type="boolean_status",
            requested_fact_key="patient_type",
            explanation="Clicking New patient button.",
        ),
    )
    ok_click, res_click, key_click = agent._validate_proposed_action(click_action, state, page_state=page_state)
    assert ok_click is True
    assert key_click == "patient_type"
    assert res_click.is_valid is True

    # 1b. _normalize_action with target='[data-chatqa-id="cand-11"]' normalizes to 'cand-11' and validates as 'New patient'
    from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction
    norm_click = agent._normalize_action(
        CompactAgentAction(
            action="browser_click",
            target='[data-chatqa-id="cand-11"]',
            reason="Click New patient button via selector hint",
            confidence=1.0,
            semantic_request=SemanticChatbotRequest(
                question_type="scalar",
                requested_fact_key="patient_type",
                explanation="Selecting New patient.",
            ),
        )
    )
    assert norm_click.target_hint == "cand-11"
    ok_norm, res_norm, key_norm = agent._validate_proposed_action(norm_click, state, page_state=page_state)
    assert ok_norm is True
    assert key_norm == "patient_type"
    assert res_norm.is_valid is True

    # 2. Mid-conversation readback confirmation after date_of_birth='2019-05-15' is disclosed
    state.qa_memory.tracked_facts["patient_type"].disclosed = True
    state.qa_memory.tracked_facts["child_name"].disclosed = True
    state.qa_memory.tracked_facts["date_of_birth"].disclosed = True
    state.conversation_history.append(
        ChatTurn(
            turn_id=4,
            actor="CHATBOT",
            message="May 15th, 2019. Is that right?",
            timestamp="",
        )
    )

    readback_yes = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            question_type="confirmation",
            requested_fact_key=None,
            context_type="confirmation",
            requires_confirmation=True,
            explanation="Confirming date of birth readback.",
        ),
    )
    ok_rb, res_rb, _ = agent._validate_proposed_action(readback_yes, state, page_state=page_state)
    assert ok_rb is True
    assert res_rb.is_valid is True

    # 3. Non-readback premature confirmation (when bot asks for guardian_name) is still rejected
    state.conversation_history.append(
        ChatTurn(
            turn_id=5,
            actor="CHATBOT",
            message="What is the parent or guardian's full name?",
            timestamp="",
        )
    )
    ok_prem, res_prem, _ = agent._validate_proposed_action(readback_yes, state, page_state=page_state)
    assert ok_prem is False
    assert "PREMATURE_CONFIRMATION" in res_prem.reason

    # 4. Caller-ID partial-phone readback ('Is the number ending in 4567 the best number to reach you?')
    #    with question_type='boolean_status' and requested_fact_key='patient_phone' -> APPROVED
    state.qa_memory.tracked_facts["patient_phone"] = FactStatus(
        key="patient_phone", value="5551234567", disclosed=False
    )
    state.conversation_history.append(
        ChatTurn(
            turn_id=6,
            actor="CHATBOT",
            message="Is the number ending in 4567 the best number to reach you?",
            timestamp="",
        )
    )
    phone_readback_yes = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            question_type="boolean_status",
            requested_fact_key="patient_phone",
            explanation="Confirming phone ending in 4567.",
        ),
    )
    ok_ph, res_ph, key_ph = agent._validate_proposed_action(phone_readback_yes, state, page_state=page_state)
    assert ok_ph is True
    assert key_ph == "patient_phone"
    assert res_ph.is_valid is True


def test_12_disabled_button_labeled_in_prompt_and_fast_fails_browser_click():
    """
    Verify:
    1. _build_page_context() tags is_enabled=False elements with [DISABLED ...] and
       invalidates its DOM cache when is_enabled flips from False -> True.
    2. _execute_action(BROWSER_CLICK) fast-fails with a clear DISABLED message without
       calling context.click() (preventing 30s Playwright hangs).
    """
    from backend.app.application.agent.autonomous_qa_agent import (
        AgentAction,
        AgentActionType,
        AutonomousQAAgent,
    )
    from backend.app.domain.models.navigation import PageState, UIElementCandidate

    agent = AutonomousQAAgent.__new__(AutonomousQAAgent)
    agent._last_dom_hash = None
    agent._cached_page_ctx = None

    disabled_btn = UIElementCandidate(
        id="cand-18",
        tag_name="button",
        role="button",
        accessible_name="Send",
        text="Send",
        selector_hint='[data-chatqa-id="cand-18"]',
        is_visible=True,
        is_enabled=False,
    )
    ps_disabled = PageState(
        url="https://clinic.example.com/chat",
        title="Chat",
        inferred_screen_type="CHATBOT",
        interactive_elements=[disabled_btn],
    )
    ctx_disabled = agent._build_page_context(ps_disabled)
    assert "[DISABLED" in ctx_disabled

    enabled_btn = disabled_btn.model_copy(update={"is_enabled": True})
    ps_enabled = PageState(
        url="https://clinic.example.com/chat",
        title="Chat",
        inferred_screen_type="CHATBOT",
        interactive_elements=[enabled_btn],
    )
    ctx_enabled = agent._build_page_context(ps_enabled)
    assert "[DISABLED" not in ctx_enabled

    # Fast-fail check in _execute_action(BROWSER_CLICK)
    fake_loc = MagicMock()
    fake_loc.count.return_value = 1
    fake_loc.is_disabled.return_value = True

    fake_page = MagicMock()
    fake_page.locator.return_value.first = fake_loc
    fake_page.click.side_effect = AssertionError("click() must not be called on a disabled button!")

    fake_adapter = MagicMock()
    fake_adapter.get_page.return_value = fake_page
    agent.playwright = fake_adapter
    agent._resolve_element_context = lambda hint, ps: ('[data-chatqa-id="cand-18"]', fake_page)

    ok, err, bot_msg, dur = agent._execute_action(
        AgentAction(action_type=AgentActionType.BROWSER_CLICK, target_hint="cand-18"),
        ps_disabled,
        MagicMock(),
    )
    assert ok is False
    assert "DISABLED" in (err or "")
    fake_page.click.assert_not_called()







