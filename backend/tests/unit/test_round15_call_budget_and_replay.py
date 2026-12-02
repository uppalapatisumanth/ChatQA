"""
Round 15 Unit Tests — Readiness Call Gating, Startup-Only models.list Health Check,
Per-Attempt --max-gemini-calls Enforcement, 10-Step Call Budget (<= 12 calls),
and Full-Run Record/Replay with Zero Network Calls.
Zero Gemini calls.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent, CompactAgentAction
from backend.app.application.harness.provider_health_gate import ProviderHealthGate
from backend.app.application.harness.quota_ledger import global_quota_ledger
from backend.app.application.harness.run_execution_context import RunExecutionContext
from backend.app.application.navigation.readiness_detector import LLMReadinessDetector
from backend.app.domain.models.agent_state import StopCondition
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.domain.models.navigation import (
    ChatReadinessState,
    NavigationReadinessDecision,
    PageState,
    ScreenClassification,
    UIElementCandidate,
)
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.provider_executor import (
    LLMExecutionConfig,
    ProviderExecutionError,
    ProviderExecutor,
)
from backend.app.infrastructure.llm.router import ModelRouter, TaskProfile, TaskType
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


def _chat_page_state(screen_type: str = "CHAT_OPEN", has_input: bool = True) -> PageState:
    elems = []
    if has_input:
        elems.append(
            UIElementCandidate(
                id="cand-1",
                tag_name="textarea",
                role="textbox",
                accessible_name="Message",
                text="",
                placeholder="Type message...",
                is_visible=True,
                is_enabled=True,
                selector_hint="#chat-input",
            )
        )
    return PageState(
        url="http://127.0.0.1:8088/chat",
        title="Chat",
        inferred_screen_type=screen_type,
        visible_text_summary="Hi! How can I help?",
        interactive_elements=elems,
    )


def test_01_readiness_llm_runs_only_until_chat_ready_and_reruns_if_lost(tmp_path: Path):
    """Item 1: Readiness LLM runs only until chat is open/ready, and re-runs only if widget is lost."""
    readiness_calls = []

    fake_prov = MagicMock()
    fake_prov.name = "GeminiAdapter"
    fake_prov.model = "gemini-2.5-flash"
    fake_prov.timeout_seconds = 30.0
    fake_prov.health_check.return_value = True

    actions = [
        CompactAgentAction(action="chat_send_message", input="Hi", reasoning="s1", confidence=0.95),
        CompactAgentAction(action="chat_send_message", input="Ravi", reasoning="s2", confidence=0.95),
        CompactAgentAction(action="chat_send_message", input="7", reasoning="s3", confidence=0.95),
        CompactAgentAction(action="control_finish_pass", reasoning="done", confidence=0.95),
    ]

    def _gen_struct(response_model=None, **kwargs):
        if response_model == NavigationReadinessDecision:
            readiness_calls.append(len(readiness_calls) + 1)
            return NavigationReadinessDecision(
                screen_classification=ScreenClassification.CHAT_ACTIVE,
                chat_readiness=ChatReadinessState.READY,
                selected_element_id="cand-1",
                confidence=0.95,
                reasoning="Chat is ready",
            )
        if response_model.__name__ == "RequirementInterpretationResult":
            return response_model(requirements=[])
        return actions.pop(0)

    fake_prov.generate_structured.side_effect = _gen_struct

    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.capture_screenshot.return_value = b"png"
    fake_pw.observe_response.return_value = SimpleNamespace(
        text="Next question?", error=None, timed_out=False, is_complete=True
    )

    # Step 1: UNKNOWN (no chat surface yet -> readiness runs once)
    # Step 2: CHAT_OPEN with input (readiness skipped)
    # Step 3: UNKNOWN without input (widget lost -> readiness re-runs once)
    # Step 4: CHAT_OPEN with input (readiness skipped)
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.side_effect = [
        _chat_page_state(screen_type="UNKNOWN", has_input=False),
        _chat_page_state(screen_type="CHAT_OPEN", has_input=True),
        _chat_page_state(screen_type="UNKNOWN", has_input=False),
        _chat_page_state(screen_type="CHAT_OPEN", has_input=True),
    ]

    agent = AutonomousQAAgent(
        provider=fake_prov,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=LLMReadinessDetector(provider=fake_prov),
        evidence_dir=str(tmp_path / "ev_r1"),
    )
    scenario = QAScenario(
        id="scen-readiness",
        persona=Persona(id="p1", name="Tester", tone="polite"),
        goal="Book",
        requirements_text=["Collect name"],
        max_actions=6,
    )
    res = agent.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")
    assert res.stop_condition == StopCondition.PASS
    assert len(readiness_calls) == 2


def test_02_models_list_health_check_once_at_startup_and_exempt_from_pacing(monkeypatch):
    """Item 2: models.list runs once at startup, never per step, and is exempt from generation pacing."""
    sleep_calls = []
    monkeypatch.setattr("time.sleep", lambda s: sleep_calls.append(s))

    adapter = GeminiAdapter(api_key="fake-key", model="gemini-2.5-flash", pacing_seconds=13.0)
    fake_client = MagicMock()
    fake_client.models.list.return_value = [SimpleNamespace(name="models/gemini-2.5-flash")]
    adapter._genai_client = fake_client

    router = ModelRouter()
    router.register_provider("gemini", adapter)

    for _ in range(10):
        assert router.is_provider_available("gemini") is True

    assert fake_client.models.list.call_count == 1
    assert sleep_calls == []


def test_03_every_generation_attempt_counted_toward_max_gemini_calls_and_stops(monkeypatch):
    """Item 3: Failed and retried attempts count toward --max-gemini-calls and ledger, stopping at cap."""
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")
    adapter = GeminiAdapter(api_key="fake-key", model="gemini-2.5-flash", pacing_seconds=0.0)
    fake_client = MagicMock()
    ok_resp = SimpleNamespace(
        text='{"action": "control_finish_pass", "reasoning": "ok", "confidence": 1.0}',
        usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=5),
    )
    # Attempt 1: 500 error (retried), Attempt 2: 500 error (retried), Attempt 3: success
    fake_client.models.generate_content.side_effect = [
        RuntimeError("500 internal error"),
        RuntimeError("500 internal error"),
        ok_resp,
    ]
    adapter._genai_client = fake_client

    start_ledger = global_quota_ledger.get_used_requests("gemini-2.5-flash")
    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-2.5-flash",
        max_gemini_calls=3,
    )
    cfg = LLMExecutionConfig(initial_backoff_seconds=0.001, max_transient_retries=3)
    executor = ProviderExecutor(
        provider=adapter,
        provider_name="gemini",
        model="gemini-2.5-flash",
        config=cfg,
        run_ctx=run_ctx,
    )

    res, _rec = executor.execute_structured("Step 1", CompactAgentAction)
    assert res.action == "control_finish_pass"
    # All 3 attempts (2 failed + 1 success) counted in BOTH run_ctx and ledger
    assert run_ctx.gemini_request_count == 3
    assert global_quota_ledger.get_used_requests("gemini-2.5-flash") == start_ledger + 3

    # 4th attempt must be blocked immediately without touching the client
    with pytest.raises(ProviderExecutionError, match="Gemini call ceiling reached"):
        executor.execute_structured("Step 2", CompactAgentAction)
    assert fake_client.models.generate_content.call_count == 3


def test_04_10_step_conversation_at_most_12_generation_calls(tmp_path: Path):
    """Item 4: A 10-step conversation makes at most 10 + 2 generation calls (10 decisions + req extract + health gate)."""
    gen_calls = []

    fake_prov = MagicMock()
    fake_prov.name = "GeminiAdapter"
    fake_prov.model = "gemini-2.5-flash"
    fake_prov.timeout_seconds = 30.0
    fake_prov.health_check.return_value = True

    step_actions = [
        CompactAgentAction(action="chat_send_message", input=f"msg-{i}", reasoning=f"s{i}", confidence=0.95)
        for i in range(1, 10)
    ] + [
        CompactAgentAction(action="control_finish_pass", reasoning="10th step finish", confidence=0.95)
    ]

    def _gen_struct(response_model=None, **kwargs):
        gen_calls.append(getattr(response_model, "__name__", str(response_model)))
        if kwargs.get("prompt") == ProviderHealthGate.HEALTH_GATE_PROMPT:
            return CompactAgentAction(action="control_finish_pass", reasoning="gate ok", confidence=1.0)
        if response_model.__name__ == "RequirementInterpretationResult":
            return response_model(requirements=[])
        return step_actions.pop(0)

    fake_prov.generate_structured.side_effect = _gen_struct

    gate = ProviderHealthGate(provider=fake_prov, provider_name="gemini", model="gemini-2.5-flash")
    gate_res = gate.run_gate()
    assert gate_res.passed is True

    router = ModelRouter()
    router.register_provider("gemini", fake_prov)
    router.register_provider("gemini_fast", fake_prov)
    router.register_provider("gemini_strong", fake_prov)
    for tt in (TaskType.NAVIGATION, TaskType.REQUIREMENT_EXTRACTION, TaskType.EVALUATION_INTERPRETATION, TaskType.ORACLE_EVALUATION):
        router.set_task_rule(tt, preferred_provider="gemini_fast", profile=TaskProfile.REALTIME_FAST)

    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.capture_screenshot.return_value = b"png"
    fake_pw.observe_response.return_value = SimpleNamespace(
        text="Bot reply", error=None, timed_out=False, is_complete=True
    )
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = _chat_page_state(screen_type="CHAT_OPEN", has_input=True)

    run_ctx = RunExecutionContext(
        configured_provider="gemini",
        configured_model="gemini-2.5-flash",
        max_gemini_calls=15,
    )
    run_ctx.set_health_gate_result(gate_res)

    agent = AutonomousQAAgent(
        provider=fake_prov,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=LLMReadinessDetector(provider=fake_prov, router=router),
        router=router,
        run_ctx=run_ctx,
        evidence_dir=str(tmp_path / "ev_10"),
    )
    scenario = QAScenario(
        id="scen-10-step",
        persona=Persona(id="p1", name="Tester", tone="polite"),
        goal="Complete 10-step conversation",
        requirements_text=["Collect info"],
        max_actions=12,
    )
    res = agent.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat", run_ctx=run_ctx)

    assert res.stop_condition == StopCondition.PASS
    assert res.total_steps == 10
    assert len(gen_calls) <= 12
    assert len(gen_calls) == 12


def test_05_real_recorded_run_replays_with_zero_network_calls(tmp_path: Path, monkeypatch):
    """Item 5: A run recorded from actual prompts replays cleanly with zero network calls."""
    cache_dir = tmp_path / "real_run_cache"
    monkeypatch.setenv("CHATQA_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")

    def _make_pw_and_obs():
        pw = MagicMock(spec=PlaywrightAdapter)
        pw.streaming_config = StreamingResponseConfig()
        pw.capture_screenshot.return_value = b"png"
        pw.observe_response.side_effect = [
            SimpleNamespace(text="Hi! What is your child's name?", error=None, timed_out=False, is_complete=True),
            SimpleNamespace(text="Booked for Ravi Kumar!", error=None, timed_out=False, is_complete=True),
        ]
        obs = MagicMock(spec=PageObserver)
        obs.observe.return_value = _chat_page_state(screen_type="CHAT_OPEN", has_input=True)
        return pw, obs

    scenario = QAScenario(
        id="scen-rec-replay",
        persona=Persona(id="p1", name="Parent", tone="polite", known_facts={"child_name": "Ravi Kumar"}),
        goal="Book appointment",
        requirements_text=["Collect child name"],
        test_data={"child_name": "Ravi Kumar"},
        knowledge={"child_name": "Ravi Kumar"},
        max_actions=4,
    )

    # 1. RECORD run using GeminiAdapter + fake SDK client
    monkeypatch.setenv("CHATQA_LLM_CACHE", "record")
    rec_adapter = GeminiAdapter(api_key="fake-key", model="gemini-2.5-flash", pacing_seconds=0.0)
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text='{"requirements": [{"requirement_id": "REQ-1", "requirement_text": "Collect child name", "required_facts": ["child_name"], "procedural_obligations": [], "requires_summary_review": false, "requires_explicit_confirmation": false, "completion_condition": null, "confidence": 1.0, "ambiguity": null}]}',
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=10),
        ),
        SimpleNamespace(
            text='{"action": "chat_send_message", "input": "Ravi Kumar", "reasoning": "Provide name", "confidence": 0.95, "semantic_request": {"dialogue_act": "request_fact", "dialogue_state": "COLLECTING_FACTS", "intent": "answer", "question_type": "name", "requested_fact_key": "child_name", "addressed_turn_id": 0}}',
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=10),
        ),
        SimpleNamespace(
            text='{"action": "control_finish_pass", "reasoning": "Booked", "confidence": 0.99}',
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=10),
        ),
    ]
    rec_adapter._genai_client = fake_client

    def _make_router(prov):
        rt = ModelRouter()
        rt.register_provider("gemini", prov)
        rt.register_provider("gemini_fast", prov)
        rt.register_provider("gemini_strong", prov)
        for tt in (TaskType.NAVIGATION, TaskType.REQUIREMENT_EXTRACTION, TaskType.EVALUATION_INTERPRETATION, TaskType.ORACLE_EVALUATION):
            rt.set_task_rule(tt, preferred_provider="gemini_fast", profile=TaskProfile.REALTIME_FAST)
        return rt

    pw1, obs1 = _make_pw_and_obs()
    rt1 = _make_router(rec_adapter)
    agent1 = AutonomousQAAgent(
        provider=rec_adapter,
        playwright_adapter=pw1,
        page_observer=obs1,
        readiness_detector=LLMReadinessDetector(provider=rec_adapter, router=rt1),
        router=rt1,
        evidence_dir=str(tmp_path / "ev_rec"),
    )
    res1 = agent1.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")
    assert res1.stop_condition == StopCondition.PASS
    assert len(list(cache_dir.glob("*.json"))) == 3

    # 2. REPLAY run using GeminiAdapter(api_key=None, _genai_client=None): ZERO network calls
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("CHATQA_LLM_CACHE", "replay")
    replay_adapter = GeminiAdapter(api_key=None, model="gemini-2.5-flash", pacing_seconds=0.0)
    assert replay_adapter._genai_client is None
    assert replay_adapter.health_check() is True

    pw2, obs2 = _make_pw_and_obs()
    rt2 = _make_router(replay_adapter)
    agent2 = AutonomousQAAgent(
        provider=replay_adapter,
        playwright_adapter=pw2,
        page_observer=obs2,
        readiness_detector=LLMReadinessDetector(provider=replay_adapter, router=rt2),
        router=rt2,
        evidence_dir=str(tmp_path / "ev_replay"),
    )
    res2 = agent2.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")
    assert res2.stop_condition == StopCondition.PASS
    assert res2.total_steps == res1.total_steps
