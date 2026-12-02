"""
Milestone 13 Phase 4: Adaptive Latency & Execution Budgets Unit Tests.

Covers all 24 required test cases:
 1. scenario deadline starts correctly
 2. scenario deadline enforcement
 3. per-step timeout
 4. browser-action timeout
 5. LLM timeout
 6. remaining-budget calculation
 7. timeout before starting next step
 8. nested step timeout behavior
 9. retry stops when budget is exhausted
10. retry count enforcement
11. provider fallback under remaining budget
12. fallback stops when deadline expires
13. timeout produces TIMEOUT/BLOCKED
14. timeout never produces PASS
15. timeout never produces FAIL
16. REALTIME_FAST token budget reaches Ollama adapter
17. REASONING_STRONG token budget reaches Ollama adapter
18. token budget reaches Gemini adapter
19. telemetry records budget fields
20. streaming timeout respects scenario deadline
21. browser timeout respects step deadline
22. cleanup occurs after timeout
23. no zombie retry loop
24. existing circuit breaker semantics preserved
"""
import time
from unittest.mock import MagicMock, patch
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from pydantic import BaseModel

from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
)
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentExecutionResult,
    AgentState,
    StopCondition,
)
from backend.app.domain.models.execution_budget import (
    ExecutionBudgetConfig,
    ExecutionBudgetTracker,
)
from backend.app.domain.models.navigation import PageState
from backend.app.domain.models.scenario import (
    ExecutionPolicy,
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.router import (
    FallbackEvent,
    ModelRouter,
    PrivacyMode,
    ProviderFailureCategory,
    TaskProfile,
    TaskType,
)
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import (
    PlaywrightAdapter,
    StreamingResponseConfig,
    StreamingResponseResult,
)


class SampleResponseModel(BaseModel):
    decision: str = "ok"
    confidence: float = 1.0


def _build_test_scenario(scenario_id: str = "test-budget-01", wall_clock_timeout: float = 300.0) -> QAScenario:
    return QAScenario(
        id=scenario_id,
        goal="Verify budget controls",
        persona=Persona(id="p-01", name="BudgetTester", tone="neutral", behavioral_traits=["methodical"]),
        test_strategy=TestStrategy.HAPPY_PATH,
        risk_level=RiskLevel.LOW,
        requirements_text=["Test execution budget bounds"],
        constraints=["Do not exceed budget"],
        knowledge={"key": "val"},
        wall_clock_timeout_seconds=int(wall_clock_timeout),
        max_actions=5,
    )


def test_scenario_deadline_starts_correctly():
    """1. scenario deadline starts correctly."""
    cfg = ExecutionBudgetConfig(scenario_timeout_seconds=300.0)
    tracker = ExecutionBudgetTracker(config=cfg)
    assert tracker.scenario_deadline == tracker.scenario_start + 300.0
    assert not tracker.is_scenario_exhausted()
    assert tracker.remaining_scenario_seconds() > 295.0
    assert tracker.timeout_stage is None


def test_scenario_deadline_enforcement():
    """2. scenario deadline enforcement."""
    cfg = ExecutionBudgetConfig(scenario_timeout_seconds=0.05)
    tracker = ExecutionBudgetTracker(config=cfg)
    assert not tracker.is_scenario_exhausted()
    time.sleep(0.06)
    assert tracker.is_scenario_exhausted()
    assert tracker.timeout_stage == "SCENARIO_DEADLINE_EXCEEDED"
    assert tracker.remaining_scenario_seconds() == 0.0


def test_per_step_timeout():
    """3. per-step timeout."""
    cfg = ExecutionBudgetConfig(scenario_timeout_seconds=300.0, step_timeout_seconds=0.05)
    tracker = ExecutionBudgetTracker(config=cfg)
    tracker.start_step(1)
    assert not tracker.is_step_exhausted()
    time.sleep(0.06)
    assert tracker.is_step_exhausted()
    assert tracker.timeout_stage == "STEP_1_DEADLINE_EXCEEDED"
    assert tracker.remaining_step_seconds() == 0.0


def test_browser_action_timeout():
    """4. browser-action timeout."""
    cfg = ExecutionBudgetConfig(
        browser_action_timeout_seconds=10.0,
        step_timeout_seconds=60.0,
        scenario_timeout_seconds=300.0,
    )
    tracker = ExecutionBudgetTracker(config=cfg)
    tracker.start_step(1)
    assert tracker.effective_browser_timeout() == 10.0

    # If remaining step budget drops to 3.0s, browser action timeout is clamped
    tracker.current_step_deadline = time.time() + 3.0
    eff = tracker.effective_browser_timeout()
    assert eff <= 3.0
    assert eff >= 0.1


def test_llm_timeout():
    """5. LLM timeout."""
    cfg = ExecutionBudgetConfig(llm_timeout_seconds=30.0, step_timeout_seconds=60.0)
    tracker = ExecutionBudgetTracker(config=cfg)
    tracker.start_step(1)
    assert tracker.effective_llm_timeout() == 30.0
    assert tracker.effective_llm_timeout(provider_timeout=15.0) == 15.0

    # If remaining step budget drops to 4.0s, LLM timeout is clamped
    tracker.current_step_deadline = time.time() + 4.0
    eff = tracker.effective_llm_timeout()
    assert eff <= 4.0
    assert eff >= 0.1


def test_remaining_budget_calculation():
    """6. remaining-budget calculation."""
    cfg = ExecutionBudgetConfig(scenario_timeout_seconds=10.0, step_timeout_seconds=5.0)
    tracker = ExecutionBudgetTracker(config=cfg)
    tracker.start_step(1)
    r1_scen = tracker.remaining_scenario_seconds()
    r1_step = tracker.remaining_step_seconds()
    time.sleep(0.05)
    r2_scen = tracker.remaining_scenario_seconds()
    r2_step = tracker.remaining_step_seconds()
    assert r2_scen < r1_scen
    assert r2_step < r1_step


def test_timeout_before_starting_next_step():
    """7. timeout before starting next step."""
    mock_prov = MockProvider()
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_obs = MagicMock(spec=PageObserver)

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        scenario = _build_test_scenario()
        budget_cfg = ExecutionBudgetConfig(scenario_timeout_seconds=-1.0)
        res = agent.run(scenario, target_url="http://test.local", budget_config=budget_cfg)

        assert res.stop_condition in (StopCondition.BLOCKED, StopCondition.TIMEOUT)
        assert "SCENARIO_BUDGET_EXCEEDED" in res.stop_reason or "Execution budget exceeded" in res.stop_reason
        assert res.total_steps == 0


def test_nested_step_timeout_behavior():
    """8. nested step timeout behavior."""
    cfg = ExecutionBudgetConfig(scenario_timeout_seconds=300.0, step_timeout_seconds=60.0)
    tracker = ExecutionBudgetTracker(config=cfg)
    tracker.scenario_deadline = time.time() + 4.0
    tracker.start_step(1)
    assert tracker.current_step_deadline <= tracker.scenario_deadline
    assert tracker.remaining_step_seconds() <= 4.01


def test_retry_stops_when_budget_is_exhausted():
    """9. retry stops when budget is exhausted."""
    cfg = ExecutionBudgetConfig(min_retry_budget_seconds=5.0)
    tracker = ExecutionBudgetTracker(config=cfg)
    tracker.start_step(1)
    assert tracker.can_attempt_retry(0)

    tracker.current_step_deadline = time.time() + 3.0
    assert not tracker.can_attempt_retry(0)


def test_retry_count_enforcement():
    """10. retry count enforcement."""
    cfg = ExecutionBudgetConfig(max_retries=2, min_retry_budget_seconds=1.0)
    tracker = ExecutionBudgetTracker(config=cfg)
    tracker.start_step(1)
    assert tracker.can_attempt_retry(0)
    assert tracker.can_attempt_retry(1)
    assert not tracker.can_attempt_retry(2)


def test_provider_fallback_under_remaining_budget():
    """11. provider fallback under remaining budget."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    p_primary = MockProvider()
    p_fallback = MockProvider()
    router.register_provider("gemini", p_primary)
    router.register_provider("ollama", p_fallback)
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="gemini",
        fallback_provider="ollama",
    )

    chosen_p, chosen_k, meta = router.handle_runtime_failure(
        role=TaskProfile.REALTIME_FAST,
        failed_provider_key="gemini",
        error=RuntimeError("Primary 429"),
        task_name="NORMAL_BROWSER_DECISION",
        remaining_budget_s=25.0,
        min_budget_required=5.0,
    )
    assert chosen_p is p_fallback
    assert chosen_k == "ollama"
    assert meta["remaining_execution_budget"] == 25.0


def test_fallback_stops_when_deadline_expires():
    """12. fallback stops when deadline expires."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    p_primary = MockProvider()
    p_fallback = MockProvider()
    router.register_provider("gemini", p_primary)
    router.register_provider("ollama", p_fallback)
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="gemini",
        fallback_provider="ollama",
    )

    with pytest.raises(TimeoutError) as exc_info:
        router.handle_runtime_failure(
            role=TaskProfile.REALTIME_FAST,
            failed_provider_key="gemini",
            error=RuntimeError("Primary 429"),
            task_name="NORMAL_BROWSER_DECISION",
            remaining_budget_s=3.0,
            min_budget_required=5.0,
        )
    assert "Execution budget exhausted" in str(exc_info.value)


def test_timeout_produces_timeout_or_blocked():
    """13. timeout produces TIMEOUT/BLOCKED."""
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = TimeoutError("Inference timed out after 30s")
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_obs = MagicMock(spec=PageObserver)
    mock_obs.observe.return_value = PageState(url="http://test.local", title="Test Page", inferred_screen_type="HOME")

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        scenario = _build_test_scenario()
        res = agent.run(scenario, target_url="http://test.local")

        assert res.stop_condition in (StopCondition.TIMEOUT, StopCondition.BLOCKED)
        assert res.stop_condition == StopCondition.TIMEOUT


def test_timeout_never_produces_pass():
    """14. timeout never produces PASS."""
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = TimeoutError("Timed out")
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_obs = MagicMock(spec=PageObserver)
    mock_obs.observe.return_value = PageState(url="http://test.local", title="Test Page", inferred_screen_type="HOME")

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        res = agent.run(_build_test_scenario(), target_url="http://test.local")
        assert res.stop_condition != StopCondition.PASS
        assert "compliant" not in res.verdict_summary.lower()


def test_timeout_never_produces_fail():
    """15. timeout never produces FAIL."""
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = TimeoutError("Timed out")
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_obs = MagicMock(spec=PageObserver)
    mock_obs.observe.return_value = PageState(url="http://test.local", title="Test Page", inferred_screen_type="HOME")

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        res = agent.run(_build_test_scenario(), target_url="http://test.local")
        assert res.stop_condition != StopCondition.FAIL
        assert "violation" not in res.verdict_summary.lower()


def test_realtime_fast_token_budget_reaches_ollama_adapter():
    """16. REALTIME_FAST token budget reaches Ollama adapter."""
    adapter = OllamaAdapter(base_url="http://127.0.0.1:11434", model="qwen2.5-coder:7b")

    captured_payload = {}
    def mock_post(url, json=None, **kwargs):
        nonlocal captured_payload
        captured_payload = json
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "response": '{"decision": "fast_step", "confidence": 0.95}',
            "prompt_eval_count": 50,
            "eval_count": 20,
        }
        return mock_res

    with patch("httpx.Client.post", side_effect=mock_post):
        adapter.generate_structured(
            prompt="Hello",
            response_model=SampleResponseModel,
            max_tokens=128,
            task="REALTIME_FAST",
        )

    assert captured_payload["options"]["num_predict"] == 128
    last_telem = adapter.get_last_telemetry()
    assert last_telem is not None
    assert last_telem.requested_max_tokens == 128


def test_reasoning_strong_token_budget_reaches_ollama_adapter():
    """17. REASONING_STRONG token budget reaches Ollama adapter."""
    adapter = OllamaAdapter(base_url="http://127.0.0.1:11434", model="qwen2.5-coder:7b")

    captured_payload = {}
    def mock_post(url, json=None, **kwargs):
        nonlocal captured_payload
        captured_payload = json
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "response": '{"decision": "deep_reasoning", "confidence": 0.99}',
            "prompt_eval_count": 120,
            "eval_count": 200,
        }
        return mock_res

    with patch("httpx.Client.post", side_effect=mock_post):
        adapter.generate_structured(
            prompt="Evaluate deep policy",
            response_model=SampleResponseModel,
            max_tokens=512,
            task="REASONING_STRONG",
        )

    assert captured_payload["options"]["num_predict"] == 512
    last_telem = adapter.get_last_telemetry()
    assert last_telem is not None
    assert last_telem.requested_max_tokens == 512


def test_token_budget_reaches_gemini_adapter():
    """18. token budget reaches Gemini adapter."""
    adapter = GeminiAdapter(api_key="mock_test_key", model="gemini-2.5-flash")

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = '{"decision": "gemini_step", "confidence": 0.98}'
    mock_resp.usage_metadata = MagicMock(prompt_token_count=100, candidates_token_count=45)
    mock_client.models.generate_content.return_value = mock_resp
    adapter._genai_client = mock_client

    # Call with new SDK — verify telemetry fields (the primary contract)
    adapter.generate_structured(
        prompt="Test structured",
        response_model=SampleResponseModel,
        max_tokens=512,
        timeout=15.0,
        task="REASONING_STRONG",
    )
    # Confirm the new SDK path was actually invoked
    mock_client.models.generate_content.assert_called_once()

    last_telem = adapter.get_last_telemetry()
    assert last_telem is not None
    assert last_telem.requested_max_tokens == 512
    assert last_telem.timeout_s == 15.0


def test_telemetry_records_budget_fields():
    """19. telemetry records budget fields."""
    mock_prov = MockProvider()
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_obs = MagicMock(spec=PageObserver)
    mock_obs.observe.return_value = PageState(url="http://test.local", title="Test Page", inferred_screen_type="HOME")

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        res = agent.run(_build_test_scenario(), target_url="http://test.local")

        assert res.budget_telemetry is not None
        assert "scenario_budget_seconds" in res.budget_telemetry
        assert "step_budget_seconds" in res.budget_telemetry
        assert "scenario_remaining_seconds" in res.budget_telemetry

        assert len(res.action_records) > 0
        rec = res.action_records[0]
        assert rec.scenario_budget_s == 300.0
        assert rec.step_budget_s == 60.0
        assert rec.remaining_budget_s is not None


def test_streaming_timeout_respects_scenario_deadline():
    """20. streaming timeout respects scenario deadline."""
    mock_prov = MockProvider()
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_pw.streaming_config = StreamingResponseConfig(max_total_timeout=25.0)
    mock_obs = MagicMock(spec=PageObserver)

    captured_config = None
    def mock_observe_resp(config=None, **kwargs):
        nonlocal captured_config
        captured_config = config
        return StreamingResponseResult(
            text="Hello bot",
            message_count=1,
            is_stable=True,
            stability_duration_ms=1500.0,
            dom_quiet_duration_ms=500.0,
            total_duration_ms=2000.0,
        )
    mock_pw.observe_response = mock_observe_resp

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        agent.budget_tracker = ExecutionBudgetTracker()
        agent.budget_tracker.start_step(1)
        agent.budget_tracker.current_step_deadline = time.time() + 6.0

        action = AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="Test message",
        )
        agent._execute_action(action, None, AgentState(execution_id="test", goal="g", requirements=["r"]))

        assert captured_config is not None
        assert captured_config.max_total_timeout <= 6.0


def test_browser_timeout_respects_step_deadline():
    """21. browser timeout respects step deadline."""
    mock_prov = MockProvider()
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_pw.page = MagicMock()
    mock_obs = MagicMock(spec=PageObserver)

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        agent.budget_tracker = ExecutionBudgetTracker()
        agent.budget_tracker.start_step(1)
        agent.budget_tracker.current_step_deadline = time.time() + 2.5

        action = AgentAction(
            action_type=AgentActionType.BROWSER_CLICK,
            target_hint="#submit-btn",
        )
        with patch.object(agent, "_resolve_element_context", return_value=("#submit-btn", mock_pw.page)):
            agent._execute_action(action, None, AgentState(execution_id="test", goal="g", requirements=["r"]))

        args, kwargs = mock_pw.page.wait_for_selector.call_args
        assert kwargs["timeout"] <= 2550
        assert kwargs["timeout"] >= 100


def test_cleanup_occurs_after_timeout():
    """22. cleanup occurs after timeout."""
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = TimeoutError("Wall-clock timeout")
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_obs = MagicMock(spec=PageObserver)
    mock_obs.observe.return_value = PageState(url="http://test.local", title="Test Page", inferred_screen_type="HOME")

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        agent.run(_build_test_scenario(), target_url="http://test.local")
        mock_pw.stop.assert_called_once()


def test_no_zombie_retry_loop():
    """23. no zombie retry loop."""
    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = RuntimeError("Continuous network glitch")
    mock_pw = MagicMock(spec=PlaywrightAdapter)
    mock_obs = MagicMock(spec=PageObserver)
    mock_obs.observe.return_value = PageState(url="http://test.local", title="Test Page", inferred_screen_type="HOME")

    with TemporaryDirectory() as tmp_dir:
        agent = AutonomousQAAgent(
            provider=mock_prov,
            playwright_adapter=mock_pw,
            page_observer=mock_obs,
            evidence_dir=tmp_dir,
        )
        b_cfg = ExecutionBudgetConfig(scenario_timeout_seconds=300.0, step_timeout_seconds=3.0, min_retry_budget_seconds=5.0)
        res = agent.run(_build_test_scenario(), target_url="http://test.local", budget_config=b_cfg)

        assert res.stop_condition == StopCondition.TIMEOUT
        assert res.total_steps <= 1


def test_existing_circuit_breaker_semantics_preserved():
    """24. existing circuit breaker semantics preserved."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    p_primary = MockProvider()
    p_fallback = MockProvider()
    router.register_provider("gemini", p_primary)
    router.register_provider("ollama", p_fallback)
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="gemini",
        fallback_provider="ollama",
    )

    category, cooldown_s, reason = router.record_provider_failure(
        "gemini",
        RuntimeError("429 Resource has been exhausted"),
    )
    assert category == ProviderFailureCategory.RATE_LIMIT_429
    assert cooldown_s >= 60.0
    assert router.is_provider_in_cooldown("gemini")
