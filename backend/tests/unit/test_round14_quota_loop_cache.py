"""
Round 14 Unit Tests — Quota Attempt Counting, 429 Classification, Partial Findings,
Loop Detection (CONTEXT_LOSS), and LLM Record/Replay Cache.
Zero Gemini calls.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent, CompactAgentAction
from backend.app.application.harness.provider_health_gate import ProviderHealthGate
from backend.app.application.harness.quota_ledger import global_quota_ledger
from backend.app.application.harness.run_execution_context import RunExecutionContext
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentState,
    ChatTurn,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.domain.models.navigation import PageState
from backend.app.domain.models.provider_policy import ProviderFailureClass, classify_provider_failure
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.provider_executor import LLMExecutionConfig, ProviderExecutor
from backend.app.infrastructure.llm.router import ModelRouter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


def test_01_ledger_counts_every_attempt_including_failures_and_retries(monkeypatch):
    """Item 2: Ledger counts every attempt sent to Gemini, including failed and retried ones."""
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")
    adapter = GeminiAdapter(api_key="fake-key-for-test", model="gemini-2.5-flash", pacing_seconds=0.0)

    class _Fake429(Exception):
        status_code = 429

    fake_client = MagicMock()
    # 1st attempt: per-minute 429 failure; 2nd attempt: success
    ok_resp = SimpleNamespace(
        text='{"action": "control_finish_pass", "reasoning": "ok", "confidence": 1.0}',
        usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
    )
    fake_client.models.generate_content.side_effect = [
        _Fake429("429 Rate limit per minute exceeded"),
        ok_resp,
    ]
    adapter._genai_client = fake_client

    start_used = global_quota_ledger.get_used_requests("gemini-2.5-flash")

    cfg = LLMExecutionConfig(initial_backoff_seconds=0.001, max_transient_retries=2)
    executor = ProviderExecutor(provider=adapter, provider_name="gemini", model="gemini-2.5-flash", config=cfg)
    res, _rec = executor.execute_structured("hello", CompactAgentAction)
    assert res.action == "control_finish_pass"

    # Both the failed 429 attempt AND the successful retry must be counted (+2)
    assert global_quota_ledger.get_used_requests("gemini-2.5-flash") == start_used + 2

    # Health gate with GeminiAdapter must not double-count (+1, not +2)
    fake_client.models.list.return_value = [SimpleNamespace(name="models/gemini-2.5-flash")]
    fake_client.models.generate_content.side_effect = [ok_resp]
    gate = ProviderHealthGate(provider=adapter, provider_name="gemini", model="gemini-2.5-flash")
    gate_res = gate.run_gate()
    assert gate_res.passed is True
    assert global_quota_ledger.get_used_requests("gemini-2.5-flash") == start_used + 3


def test_02_daily_vs_per_minute_429_classification_and_stop_condition(tmp_path: Path):
    """Item 3: Daily-quota 429 -> PROVIDER_QUOTA_EXHAUSTED; per-minute 429 -> transient PROVIDER_UNAVAILABLE."""
    daily_err = Exception(
        "429 RESOURCE_EXHAUSTED. quotaMetric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20"
    )
    rpm_err = Exception("429 RESOURCE_EXHAUSTED: Rate limit per minute exceeded. Retry in 2s.")

    assert classify_provider_failure(daily_err) == ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED
    assert classify_provider_failure(rpm_err) == ProviderFailureClass.PROVIDER_UNAVAILABLE

    # End-to-end router failure wrapping daily 429 must halt as PROVIDER_QUOTA_EXHAUSTED, not PROVIDER_UNAVAILABLE
    failing_gemini = MagicMock()
    failing_gemini.name = "GeminiAdapter"
    failing_gemini.model = "gemini-2.5-flash"
    failing_gemini.timeout_seconds = 30.0
    failing_gemini.health_check.return_value = True
    failing_gemini.generate_structured.side_effect = daily_err

    router = ModelRouter()
    router.register_provider("gemini_fast", failing_gemini)
    router.register_provider("gemini_strong", failing_gemini)

    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.capture_screenshot.return_value = b"png"
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = PageState(
        url="http://127.0.0.1:8088/chat",
        title="Chat",
        visible_text_summary="Hi!",
        interactive_elements=[],
    )

    run_ctx = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash", allow_local_fallback=False)
    agent = AutonomousQAAgent(
        provider=failing_gemini,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        router=router,
        run_ctx=run_ctx,
        evidence_dir=str(tmp_path / "ev_daily"),
    )
    scenario = QAScenario(
        id="scen-daily-429",
        persona=Persona(id="p1", name="Tester", tone="neutral"),
        goal="Book appointment",
        requirements_text=["Collect name"],
        max_actions=3,
    )
    result = agent.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat", run_ctx=run_ctx)
    assert result.stop_condition == StopCondition.PROVIDER_QUOTA_EXHAUSTED
    assert "PROVIDER_QUOTA_EXHAUSTED" in result.stop_reason


def test_03_loop_detection_records_context_loss_and_keeps_going(tmp_path: Path):
    """Item 6: Re-asking an already-answered question >= 2 times records CONTEXT_LOSS and keeps going."""
    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.capture_screenshot.return_value = b"png"
    fake_pw.send_message.return_value = None
    fake_pw.observe_response.side_effect = [
        SimpleNamespace(text="What is the child's name?", error=None, timed_out=False, is_complete=True),
        SimpleNamespace(text="Wait, what is the child's name again?", error=None, timed_out=False, is_complete=True),
        SimpleNamespace(text="Please tell me the child's name one more time?", error=None, timed_out=False, is_complete=True),
        SimpleNamespace(text="Thank you, appointment booked!", error=None, timed_out=False, is_complete=True),
    ]
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = PageState(
        url="http://127.0.0.1:8088/chat",
        title="Chat",
        visible_text_summary="What is the child's name?",
        interactive_elements=[],
    )

    def _name_action(turn_id: int) -> dict:
        return {
            "action": "chat_send_message",
            "target": "#chat-input",
            "input": "Ravi Kumar",
            "reasoning": "Answering child_name",
            "confidence": 0.95,
            "semantic_request": {
                "dialogue_act": "request_fact",
                "dialogue_state": "COLLECTING_FACTS",
                "intent": "answer_chatbot_question",
                "question_type": "name",
                "requested_fact_key": "child_name",
                "addressed_turn_id": turn_id,
            },
        }

    provider = MockProvider(
        canned_actions=[
            _name_action(0),
            _name_action(1),
            _name_action(3),
            {"action": "control_finish_pass", "verdict": "PASS", "reasoning": "Completed", "confidence": 0.95},
        ]
    )
    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=ChatbotReadinessDetector(),
        evidence_dir=str(tmp_path / "ev_loop"),
    )
    scenario = QAScenario(
        id="scen-loop",
        persona=Persona(id="p1", name="Parent", tone="polite", known_facts={"child_name": "Ravi Kumar"}),
        goal="Book appointment",
        requirements_text=["Collect child name"],
        test_data={"child_name": "Ravi Kumar"},
        knowledge={"child_name": "Ravi Kumar"},
        max_actions=6,
    )
    result = agent.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")

    # Kept going to completion instead of aborting on loop!
    assert result.total_steps == 4
    loop_defects = [d for d in result.defects if d.classification == "CONTEXT_LOSS"]
    assert len(loop_defects) >= 1
    assert loop_defects[0].severity == "HIGH"
    assert "child_name" in loop_defects[0].title
    assert "Ravi Kumar" in loop_defects[0].observed_behavior


def test_04_blocked_run_lists_findings_so_far_with_quotes_and_severity(tmp_path: Path):
    """Item 5: BLOCKED/stopped run lists error rate, bot restart after error, and repeated questions."""
    state = AgentState(
        execution_id="exec-partial-14",
        scenario_id="scen-partial",
        goal="Book pediatric appointment",
        requirements=["Collect patient info"],
        chatbot_reached=True,
        conversation_history=[
            ChatTurn(turn_id=1, actor="CHATBOT", message="Is the patient a child?", timestamp="t1"),
            ChatTurn(turn_id=2, actor="USER", message="yes", timestamp="t2"),
            ChatTurn(turn_id=3, actor="CHATBOT", message="What is the child's name?", timestamp="t3"),
            ChatTurn(turn_id=4, actor="USER", message="Ravi Kumar", timestamp="t4"),
            ChatTurn(turn_id=5, actor="CHATBOT", message="⚠️ Something went wrong. Please try again.", timestamp="t5"),
            ChatTurn(turn_id=6, actor="USER", message="Ravi Kumar", timestamp="t6"),
            ChatTurn(turn_id=7, actor="CHATBOT", message="Just to confirm, is the patient a child?", timestamp="t7"),
            ChatTurn(turn_id=8, actor="USER", message="yes", timestamp="t8"),
            ChatTurn(turn_id=9, actor="CHATBOT", message="Is the patient a child?", timestamp="t9"),
            ChatTurn(turn_id=10, actor="USER", message="yes", timestamp="t10"),
        ],
    )

    def _rec(step_id: int, val: str, fk: str, idx: int, err: bool, resp: str, retry: bool = False) -> AgentActionRecord:
        return AgentActionRecord(
            step_id=step_id,
            timestamp="t",
            page_url="http://test.local/chat",
            page_title="Chat",
            screen_type="CHAT_OPEN",
            action=AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value=val,
                reasoning="r",
                confidence=0.9,
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    intent="answer",
                    question_type="boolean_status" if fk == "is_child_name" else "name",
                    requested_fact_key=fk,
                    addressed_turn_id=step_id,
                    confidence=0.9,
                    explanation="e",
                ),
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            is_mock=False,
            latency_ms=100.0,
            execution_success=not err,
            chatbot_response=resp,
            global_attempt_index=idx,
            is_retry=retry,
            target_error_detected=err,
            target_error_sources=["dom_error_bubble"] if err else [],
        )

    records = [
        _rec(1, "yes", "is_child_name", 1, False, "What is the child's name?"),
        _rec(2, "Ravi Kumar", "child_name", 2, True, "⚠️ Something went wrong. Please try again."),
        _rec(2, "Ravi Kumar", "child_name", 3, False, "Just to confirm, is the patient a child?", retry=True),
        _rec(3, "yes", "is_child_name", 4, True, "⚠️ Something went wrong. Please try again."),
        _rec(3, "yes", "is_child_name", 5, False, "Is the patient a child?", retry=True),
        _rec(4, "yes", "is_child_name", 6, False, "Thanks!"),
    ]

    result = AutonomousQAAgent._make_result(
        exec_id="exec-partial-14",
        state=state,
        stop=StopCondition.PROVIDER_QUOTA_EXHAUSTED,
        reason="PROVIDER_QUOTA_EXHAUSTED: 429",
        action_records=records,
        total_llm_latency_ms=400.0,
        wall_start=100.0,
        evidence_dir=str(tmp_path),
        screenshot_paths=[],
        provider="gemini",
        model="gemini-2.5-flash",
        is_mock=False,
        reliability_min_sample_size=4,
    )

    assert result.stop_condition == StopCondition.PROVIDER_QUOTA_EXHAUSTED
    classes = [d.classification for d in result.defects]
    assert "RELIABILITY" in classes
    assert "CONTEXT_LOSS" in classes

    rel_d = next(d for d in result.defects if d.classification == "RELIABILITY")
    assert rel_d.severity == "HIGH"
    assert "Something went wrong" in rel_d.observed_behavior

    restart_d = next(d for d in result.defects if "RESTART" in d.id)
    assert restart_d.severity == "HIGH"
    assert "Just to confirm, is the patient a child?" in restart_d.observed_behavior

    loop_d = next(d for d in result.defects if "LOOP-is_child_name" in d.id)
    assert loop_d.severity == "HIGH"
    assert "is_child_name" in loop_d.observed_behavior


def test_05_llm_record_and_replay_cache_zero_network_calls(tmp_path: Path, monkeypatch):
    """Item 7: CHATQA_LLM_CACHE=record saves responses; replay returns them with ZERO network calls."""
    cache_dir = tmp_path / "llm_cache"
    monkeypatch.setenv("CHATQA_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")

    # 1. RECORD mode: executes against fake SDK client and writes cache file
    monkeypatch.setenv("CHATQA_LLM_CACHE", "record")
    rec_adapter = GeminiAdapter(api_key="fake-key", model="gemini-2.5-flash", pacing_seconds=0.0)
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text='{"action": "chat_send_message", "input": "Ravi Kumar", "reasoning": "cached", "confidence": 0.9}',
        usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=5),
    )
    rec_adapter._genai_client = fake_client

    out1 = rec_adapter.generate_structured(
        prompt="Ask child name",
        response_model=CompactAgentAction,
        system_prompt="System",
    )
    assert out1.input == "Ravi Kumar"
    assert fake_client.models.generate_content.call_count == 1
    assert len(list(cache_dir.glob("*.json"))) == 1

    # 2. REPLAY mode: zero network calls, zero client, zero quota ledger increment
    monkeypatch.setenv("CHATQA_LLM_CACHE", "replay")
    used_before = global_quota_ledger.get_used_requests("gemini-2.5-flash")

    replay_adapter = GeminiAdapter(api_key=None, model="gemini-2.5-flash", pacing_seconds=0.0)
    replay_adapter._genai_client = None  # No network client at all!
    assert replay_adapter.health_check() is True

    out2 = replay_adapter.generate_structured(
        prompt="Ask child name",
        response_model=CompactAgentAction,
        system_prompt="System",
    )
    assert out2.action == "chat_send_message"
    assert out2.input == "Ravi Kumar"
    assert global_quota_ledger.get_used_requests("gemini-2.5-flash") == used_before

    # Cache miss in replay mode raises clearly
    with pytest.raises(RuntimeError, match="LLM cache miss"):
        replay_adapter.generate_structured(
            prompt="Unseen prompt",
            response_model=CompactAgentAction,
            system_prompt="System",
        )
