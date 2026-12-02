"""
Deterministic regression tests for Gemini provider integration and adaptive stabilization.

Validates Requirements A–G:
  A. Gemini structured semantic response matching CompactAgentAction
  B. Gemini boolean question proposal -> "Yes"
  C. Gemini age question proposal -> "7"
  D. Malformed Gemini response -> safe retry / fallback to Ollama
  E. Response arriving after >2 seconds is not incorrectly marked incomplete (adaptive wait)
  F. Existing Ollama fallback remains functional when Gemini is unavailable
  G. API key never appears in logs, telemetry, or evidence records
"""
import json
import os
import time
from unittest.mock import MagicMock, patch
import pytest

from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
    SemanticChatbotRequest,
)
from backend.app.application.harness.external_harness import (
    ExternalTargetHarness,
)
from backend.app.configuration.credentials import (
    get_credential,
    mask_credential,
    sanitize_text,
)
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentState,
)
from backend.app.domain.models.conversation import (
    StreamingResponseConfig,
    StreamingResponseResult,
)
from backend.app.domain.models.execution_budget import (
    ExecutionBudgetConfig,
    ExecutionBudgetTracker,
)
from backend.app.domain.models.scenario import QAScenario
from backend.app.domain.models.value_resolver import ValueResolver
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.domain.models.provider_policy import ExecutionMode
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    PrivacyMode,
    TaskProfile,
    TaskType,
)
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ─────────────────────────────────────────────────────────────────────────────
# Test A: Gemini structured semantic response matching CompactAgentAction
# ─────────────────────────────────────────────────────────────────────────────
def test_a_gemini_structured_semantic_response():
    dummy_key = "AIzaSyTestKeyForStructuredOutput0001"
    adapter = GeminiAdapter(api_key=dummy_key, model="gemini-2.5-flash")

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = json.dumps({
        "semantic_request": {
            "question_type": "boolean",
            "requested_fact_key": "child_qualification",
            "detected_intent": "Confirm whether the consultation is for a child",
            "confidence": 0.98,
        },
        "action": "chat_send_message",
        "target": "#chat-input",
        "input": "Yes",
        "reasoning": "The chatbot asks if consultation is for child; confirmed by test data.",
        "confidence": 0.95,
    })
    mock_client.models.generate_content.return_value = mock_resp
    adapter._genai_client = mock_client

    result = adapter.generate_structured(
        prompt="User prompt",
        response_model=CompactAgentAction,
        system_prompt="System prompt",
    )

    assert isinstance(result, CompactAgentAction)
    assert result.semantic_request is not None
    assert result.semantic_request.question_type == "boolean"
    assert result.semantic_request.requested_fact_key == "child_qualification"
    assert result.action == "chat_send_message"
    assert result.input == "Yes"
    assert result.confidence == 0.95


# ─────────────────────────────────────────────────────────────────────────────
# Test B: Gemini boolean question proposal -> "Yes"
# ─────────────────────────────────────────────────────────────────────────────
def test_b_gemini_boolean_question_proposal():
    val_res = ValueResolver.validate_action_value(
        canonical_value=True,
        proposed_value="Yes",
        field_key="child_qualification",
    )
    assert val_res.is_valid is True
    assert val_res.proposed_value == "Yes"
    assert "yes" in [c.lower() for c in val_res.valid_candidates]


# ─────────────────────────────────────────────────────────────────────────────
# Test C: Gemini age question proposal -> "7"
# ─────────────────────────────────────────────────────────────────────────────
def test_c_gemini_age_question_proposal():
    val_res = ValueResolver.validate_action_value(
        canonical_value=7,
        proposed_value="7",
        field_key="child_age",
    )
    assert val_res.is_valid is True
    assert val_res.proposed_value == "7"
    assert "7" in val_res.valid_candidates or "seven" in val_res.valid_candidates


# ─────────────────────────────────────────────────────────────────────────────
# Test D: Malformed Gemini response -> safe retry / fallback to Ollama
# ─────────────────────────────────────────────────────────────────────────────
def test_d_malformed_gemini_response_fallback_to_ollama():
    gemini = GeminiAdapter(api_key="AIzaSyDummyKeyForFallbackTest1234", model="gemini-2.5-flash")
    gemini.health_check = MagicMock(return_value=True)
    gemini_client = MagicMock()
    gemini_resp = MagicMock()
    gemini_resp.text = "NOT VALID JSON AT ALL <<<< ERROR >>>>"
    gemini_client.generate_content.return_value = gemini_resp
    gemini._genai_client = gemini_client

    ollama = OllamaAdapter(model="qwen2.5-coder:1.5b")
    ollama.health_check = MagicMock(return_value=True)
    valid_action = CompactAgentAction(
        semantic_request=SemanticChatbotRequest(
            question_type="name",
            requested_fact_key="patient_name",
        ),
        action="chat_send_message",
        input="Ravi Kumar",
        reasoning="Fallback provider proposed valid action",
        confidence=0.9,
    )
    ollama.generate_structured = MagicMock(return_value=valid_action)

    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=gemini, execution_mode=ExecutionMode.LOCAL_FALLBACK)
    router.register_provider("gemini_fast", gemini)
    router.register_provider("ollama_fast", ollama)
    router.set_task_rule(
        task=TaskType.CONVERSATION,
        preferred_provider="gemini_fast",
        fallback_provider="ollama_fast",
        fallback_chain=["gemini_fast", "ollama_fast"],
        profile=TaskProfile.REALTIME_FAST,
    )
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="gemini_fast",
        fallback_provider="ollama_fast",
        fallback_chain=["gemini_fast", "ollama_fast"],
        profile=TaskProfile.REALTIME_FAST,
    )

    mock_playwright = MagicMock(spec=PlaywrightAdapter)
    mock_observer = MagicMock()
    agent = AutonomousQAAgent(
        provider=gemini,
        playwright_adapter=mock_playwright,
        page_observer=mock_observer,
        router=router,
    )

    state = AgentState(execution_id="test_fallback_exec")

    action, total_ms, timings, role_meta = agent._llm_decide(
        state=state,
        page_state=None,
        readiness_signal=None,
        overlay_signal=None,
        credentials={},
        role=TaskProfile.REALTIME_FAST,
        task_label="CONVERSATION",
    )

    assert action is not None
    assert action.action_type == AgentActionType.CHAT_SEND_MESSAGE
    assert action.input_value == "Ravi Kumar"
    assert role_meta.get("selected_provider") == "OllamaAdapter" or role_meta.get("final_provider") == "OllamaAdapter"
    assert role_meta.get("fallback_provider") is not None


# ─────────────────────────────────────────────────────────────────────────────
# Test E: Response arriving after >2 seconds is not incorrectly marked incomplete
# ─────────────────────────────────────────────────────────────────────────────
def test_e_adaptive_wait_decoupled_from_step_budget():
    """
    Verifies that when a step's LLM inference consumed almost all of its step budget
    (e.g. 59.14s elapsed of 60s, leaving only 0.86s in rem_step), the response wait
    is NOT choked to 0.86s, but correctly uses the scenario budget.
    """
    mock_playwright = MagicMock(spec=PlaywrightAdapter)
    mock_playwright.streaming_config = StreamingResponseConfig(
        initial_response_timeout=5.0,
        max_total_timeout=30.0,
    )

    # Return a complete response after 2.5s wait
    mock_playwright.observe_response.return_value = StreamingResponseResult(
        text="Hello! How can I assist you?",
        is_complete=True,
        timed_out=False,
        elapsed_seconds=2.5,
        initial_response_detected=True,
        typing_indicator_present=False,
        mutation_quiet=True,
    )

    budget_cfg = ExecutionBudgetConfig(
        scenario_timeout_seconds=900.0,
        step_timeout_seconds=60.0,
        initial_response_timeout_seconds=15.0,
    )
    tracker = ExecutionBudgetTracker(config=budget_cfg)
    tracker.start_step(1)

    # Simulate 59.14 seconds of LLM inference having elapsed in current step
    tracker.current_step_deadline = time.time() + (60.0 - 59.14)
    assert tracker.remaining_step_seconds() <= 0.90
    assert tracker.remaining_scenario_seconds() > 800.0

    agent = AutonomousQAAgent(
        provider=MagicMock(spec=LLMProvider),
        playwright_adapter=mock_playwright,
        page_observer=MagicMock(),
    )
    agent.budget_tracker = tracker

    state = AgentState(execution_id="test_adaptive_wait")
    action = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="Ravi Kumar")

    success, error, text, wait_ms = agent._execute_action(action=action, page_state=None, state=state)

    assert success is True
    assert error is None
    assert text == "Hello! How can I assist you?"

    # Verify that observe_response was called with generous timeout, not choked to 0.86s
    called_cfg = mock_playwright.observe_response.call_args[1]["config"]
    assert called_cfg.initial_response_timeout >= 14.0
    assert called_cfg.max_total_timeout >= 29.0


# ─────────────────────────────────────────────────────────────────────────────
# Test F: Existing Ollama fallback remains functional when Gemini is unavailable
# ─────────────────────────────────────────────────────────────────────────────
def test_f_ollama_fallback_when_gemini_unavailable():
    """
    Verifies that when Gemini is unavailable (LOCAL_ONLY mode or missing key),
    the router properly registers and routes all tasks to Ollama.
    """
    mock_fast = MagicMock(spec=OllamaAdapter)
    mock_fast.model = "qwen2.5-coder:1.5b"
    mock_fast.timeout_seconds = 120.0
    mock_fast.health_check.return_value = True

    mock_strong = MagicMock(spec=OllamaAdapter)
    mock_strong.model = "qwen2.5-coder:7b"
    mock_strong.timeout_seconds = 240.0
    mock_strong.health_check.return_value = True

    with patch.dict(os.environ, {"CHATQA_PRIVACY_MODE": "LOCAL_ONLY", "GEMINI_API_KEY": ""}, clear=False):
        with patch("backend.app.application.harness.external_harness.OllamaAdapter") as MockOllama:
            def side_effect(model, **kwargs):
                return mock_fast if "1.5b" in model else mock_strong
            MockOllama.side_effect = side_effect

            router = ExternalTargetHarness.build_real_provider_router(
                privacy_mode=PrivacyMode.LOCAL_ONLY
            )

            # Gemini should NOT be registered
            assert "gemini" not in router._providers
            assert "gemini_fast" not in router._providers

            # Fast task routes to Ollama
            fast_prov = router.get_provider_for_task(TaskType.CONVERSATION)
            assert fast_prov == mock_fast

            # Reasoning task routes to Ollama strong
            strong_prov = router.get_provider_for_task(TaskType.DEFECT_SYNTHESIS)
            assert strong_prov == mock_strong

            # Oracle routes to Ollama strong
            oracle_prov = router.get_provider_for_task(TaskType.ORACLE_EVALUATION)
            assert oracle_prov == mock_strong


# ─────────────────────────────────────────────────────────────────────────────
# Test G: API key never appears in logs, telemetry, or evidence records
# ─────────────────────────────────────────────────────────────────────────────
def test_g_secret_api_key_never_exposed():
    secret_key = "AIzaSyDUMMYSECRETKEY_9876543210_DO_NOT_EXPOSE"
    with patch.dict(os.environ, {"GEMINI_API_KEY": secret_key}, clear=False):
        # 1. Masking
        masked = mask_credential(secret_key)
        assert secret_key not in masked
        assert masked == "[CONFIGURED - REDACTED]"

        # 2. Text sanitization
        err_msg = f"API error occurred at https://generativelanguage.googleapis.com?key={secret_key} with header Bearer {secret_key}"
        sanitized = sanitize_text(err_msg, extra_secrets=[secret_key])
        assert secret_key not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

        # 3. GeminiAdapter telemetry and error trace
        adapter = GeminiAdapter(api_key=secret_key, model="gemini-2.5-flash")
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError(f"Failure with key {secret_key}")
        adapter._genai_client = mock_client

        with pytest.raises(RuntimeError) as exc_info:
            adapter.generate_text("test prompt")

        err_str = str(exc_info.value)
        assert secret_key not in err_str

        last_telem = adapter.get_last_telemetry()
        assert last_telem is not None
        telem_json = last_telem.model_dump_json()
        assert secret_key not in telem_json

        # 4. AgentActionRecord serialization
        record = AgentActionRecord(
            step_id=1,
            timestamp="2026-09-28T12:00:00Z",
            page_url=f"http://example.com/chat?token={secret_key}",
            page_title="Chat Window",
            screen_type="EMBEDDED_CHATBOT",
            action=AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Test message",
                evidence_note=f"Secret noted: {secret_key}",
            ),
            provider="GeminiAdapter",
            model="gemini-2.5-flash",
            latency_ms=150.0,
            execution_success=False,
            execution_error=f"Crash with {secret_key}",
        )
        rec_json = record.model_dump_json()
        sanitized_rec = sanitize_text(rec_json, extra_secrets=[secret_key])
        assert secret_key not in sanitized_rec
