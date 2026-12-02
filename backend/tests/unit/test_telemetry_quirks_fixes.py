"""Offline unit tests for guard escalation model logging and transient-retry phase_timings isolation."""
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent, CompactAgentAction
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector, LLMReadinessDetector
from backend.app.domain.models.agent_state import StopCondition
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.domain.models.navigation import PageState
from backend.app.domain.models.provider_policy import ExecutionMode
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.value_resolver import ValueResolver
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.llm_cache import save_cached_structured
from backend.app.infrastructure.llm.router import ModelRouter, TaskProfile, TaskType
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.tests.unit.test_round16_compound_context_loss_replay import (
    _FakeEvoberryReplayPlaywright,
    _build_evoberry_replay_scenario,
    _evoberry_page_state,
    _get_replay_cache_dir,
)


def test_01_guard_escalate_log_reports_actual_strong_model_not_hardcoded_ollama(tmp_path: Path, monkeypatch, capsys):
    """Quirk A: GUARD ESCALATE prints the real configured STRONG provider/model instead of hardcoded qwen2.5-coder:7b."""
    # 1. Verify read-only target description across both Gemini and Ollama routers without calling health_check()
    ollama_stub = MagicMock()
    ollama_stub.__class__.__name__ = "OllamaAdapter"
    ollama_stub.model = "qwen2.5-coder:7b"
    ollama_router = ModelRouter(execution_mode=ExecutionMode.LOCAL_FALLBACK)
    ollama_router.register_provider("ollama_strong", ollama_stub)
    ollama_router.set_task_rule(
        TaskType.EVALUATION_INTERPRETATION,
        preferred_provider="ollama_strong",
        profile=TaskProfile.REASONING_STRONG,
    )
    ag_ollama = AutonomousQAAgent(
        provider=ollama_stub,
        playwright_adapter=MagicMock(spec=PlaywrightAdapter),
        page_observer=MagicMock(spec=PageObserver),
        readiness_detector=ChatbotReadinessDetector(),
        router=ollama_router,
        evidence_dir=str(tmp_path / "ev_ollama_desc"),
    )
    assert ag_ollama._describe_strong_escalation_target() == "OllamaAdapter/qwen2.5-coder:7b"
    assert ollama_stub.health_check.call_count == 0

    # 2. End-to-end offline replay under GeminiAdapter: GUARD ESCALATE must log GeminiAdapter/gemini-2.5-flash
    src_cache = _get_replay_cache_dir()
    replay_cache = tmp_path / "esc_log_replay_cache"
    shutil.copytree(src_cache, replay_cache)

    step8_file = next(replay_cache.glob("7c81af5115*.json"))
    step8_data = json.loads(step8_file.read_text(encoding="utf-8"))
    base_prompt = step8_data["prompt"]
    sys_prompt = step8_data["system_prompt"]

    mismatch_resp = CompactAgentAction.model_validate({
        "action": "chat_send_message",
        "target": None,
        "input": "Ravi Kumar, 99",
        "reasoning": "Combined compound mismatch to trigger guard escalation.",
        "confidence": 0.9,
        "semantic_request": step8_data["response"]["semantic_request"],
    })
    monkeypatch.setenv("CHATQA_LLM_CACHE_DIR", str(replay_cache))
    save_cached_structured("gemini-2.5-flash", base_prompt, CompactAgentAction, mismatch_resp, sys_prompt)

    age_cands = ValueResolver.get_deterministic_candidates("7")
    expected_reason = (
        "COMPOUND_SPLIT_MISMATCH: Combined reply 'Ravi Kumar, 99' did not match canonical test data "
        "for all requested fields ['child_name', 'child_age']. Answer ONE field at a time "
        "(starting with 'child_age': canonical '7')."
    )
    expected_feedback = (
        f"VALIDATION REJECTION: {expected_reason} "
        f"Do NOT combine multiple fields into one answer. "
        f"Answer ONLY ONE field at a time using canonical value '7' "
        f"for field 'child_age' (valid candidates: {age_cands}) and set "
        f"semantic_request.requested_fact_key='child_age'."
    )
    fb_block = f"\n[CRITICAL PRE-EXECUTION ACTION VALIDATION FEEDBACK]\n{expected_feedback}"
    retry_prompt = base_prompt.replace("\n# CURRENT PAGE", f"{fb_block}\n\n# CURRENT PAGE", 1)
    esc_prompt = retry_prompt.replace("STEP 8 - TASK: NORMAL_CHAT_RESPONSE", "STEP 8 - TASK: COMPLEX_REASONING", 1)
    for pr in (retry_prompt, esc_prompt):
        save_cached_structured("gemini-2.5-flash", pr, CompactAgentAction, mismatch_resp, sys_prompt)

    monkeypatch.setenv("CHATQA_LLM_CACHE", "replay")
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")
    monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    replay_adapter = GeminiAdapter(api_key=None, model="gemini-2.5-flash", pacing_seconds=0.0)
    assert replay_adapter._genai_client is None

    bot_responses = [
        "Hi! How can I help you today?",
        "Sure, I can help you schedule a test appointment at Sunrise Children’s Hospital. First, is the patient a child?",
        "⚠️ Something went wrong. Please try again.",
        "Great! Could you please provide the child’s full name?",
        "Thank you. How old is Ravi Kumar?",
        "Wonderful! What type of appointment would Ravi need today? (e.g., General Pediatrics, Pediatric Cardiology, Pediatric ENT, Pediatric Dermatology, Pediatric Orthopedics, Pediatric Neurology)",
        "Sure! When would you like to schedule the appointment? Please let me know the preferred date (e.g., Monday, Tuesday, etc.).",
        "Great! What time on Tuesday would you prefer for the appointment? (e.g., 10:00\u202fAM, 2:00\u202fPM, etc.)",
        "Thank you! To complete the booking, I’ll need a few more details.\n\nWhat is the child’s full name?\nHow old is the child?\n\nOnce we have that, we’ll ask for the parent/guardian’s name and phone number.",
        "Thanks!",
    ]
    fake_pw = _FakeEvoberryReplayPlaywright(bot_responses)
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = _evoberry_page_state()

    router = ModelRouter(execution_mode=ExecutionMode.GEMINI_CERTIFIED)
    router.register_provider("gemini", replay_adapter)
    router.register_provider("gemini_fast", replay_adapter)
    router.register_provider("gemini_strong", replay_adapter)
    for tt in (TaskType.NAVIGATION, TaskType.REQUIREMENT_EXTRACTION, TaskType.EVALUATION_INTERPRETATION, TaskType.ORACLE_EVALUATION):
        router.set_task_rule(tt, preferred_provider="gemini_fast", profile=TaskProfile.REALTIME_FAST)

    agent = AutonomousQAAgent(
        provider=replay_adapter,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=LLMReadinessDetector(provider=replay_adapter, router=router),
        router=router,
        evidence_dir=str(tmp_path / "ev_esc_log"),
    )
    capsys.readouterr()
    result = agent.run(scenario=_build_evoberry_replay_scenario(max_actions=8), target_url="https://www.evoberry.ai/chat/boj59kjb")
    out = capsys.readouterr().out

    assert result.stop_condition != StopCondition.BLOCKED
    assert "GUARD ESCALATE ->" in out
    assert "Escalating decision to STRONG model (GeminiAdapter/gemini-2.5-flash)." in out
    assert "qwen2.5-coder:7b" not in out


def test_02_transient_retry_attempt2_records_own_zero_llm_phase_timings(tmp_path: Path, monkeypatch):
    """Quirk B: Transient retry Attempt 2 records zero LLM inference_ms and its own measured retry/settle timings."""
    monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.015")

    class _SlowDecisionProvider(MockProvider):
        def generate_structured(self, prompt, response_model, system_prompt=None, **kwargs):
            if response_model.__name__ == "RequirementInterpretationResult":
                return super().generate_structured(prompt, response_model, system_prompt=system_prompt, **kwargs)
            time.sleep(0.025)  # Distinct measurable Attempt 1 LLM latency (>20ms)
            return response_model.model_validate({
                "action": "chat_send_message",
                "input": "yes",
                "reasoning": "Answer boolean",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "boolean_status",
                    "requested_fact_key": "is_child_name",
                    "addressed_turn_id": None,
                },
            })

    obs_calls = {"n": 0}

    def _observe_side_effect(*args, **kwargs):
        obs_calls["n"] += 1
        if obs_calls["n"] == 1:
            time.sleep(0.005)
            return SimpleNamespace(text="⚠️ Something went wrong. Please try again.", error=None, timed_out=False, is_complete=True)
        time.sleep(0.030)  # Distinct measurable Attempt 2 response_wait_ms (>25ms)
        return SimpleNamespace(text="Great! What is the child's name?", error=None, timed_out=False, is_complete=True)

    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.capture_screenshot.return_value = b"png"
    fake_pw.observe_response.side_effect = _observe_side_effect

    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = PageState(
        url="http://127.0.0.1:8088/chat",
        title="Chat",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[],
        visible_text_summary="Is the patient a child?",
    )

    scenario = QAScenario(
        id="scen-retry-timings",
        persona=Persona(id="p1", name="Parent", tone="polite", known_facts={"is_child_name": "yes"}),
        goal="Book appointment",
        requirements_text=["Confirm child status"],
        test_data={"is_child_name": "yes"},
        knowledge={"is_child_name": "yes"},
        max_actions=1,
    )
    agent = AutonomousQAAgent(
        provider=_SlowDecisionProvider(),
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=ChatbotReadinessDetector(),
        evidence_dir=str(tmp_path / "ev_retry_timings"),
    )
    result = agent.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")

    assert len(result.action_records) == 2
    att1, att2 = result.action_records[0], result.action_records[1]

    # Attempt 1 preserved its own LLM inference latency
    assert att1.attempt_number == 1
    assert att1.is_retry is False
    assert att1.target_error_detected is True
    assert att1.phase_timings["inference_ms"] >= 20.0

    # Attempt 2 did NOT invoke LLM and must NOT copy Attempt 1's inference_ms or response_wait_ms
    assert att2.attempt_number == 2
    assert att2.is_retry is True
    assert att2.execution_success is True
    assert att2.latency_ms == 0.0
    assert att2.phase_timings["inference_ms"] == 0.0
    assert att2.phase_timings["prompt_construction_ms"] == 0.0
    assert att2.phase_timings["parsing_ms"] == 0.0
    assert att2.phase_timings["validation_ms"] == 0.0
    assert att2.phase_timings["response_wait_ms"] >= 25.0
    assert att2.phase_timings["response_wait_ms"] != att1.phase_timings["response_wait_ms"]
    assert att2.phase_timings["retry_cooldown_ms"] == 15.0
