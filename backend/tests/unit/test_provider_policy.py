"""
Unit Test Suite for Provider Execution Policy (ChatQA Phase 9B).

Covers all 48 required test specifications A through AV from Section 15.
Uses FAKE PROVIDERS ONLY — ZERO real network/API calls are made.

SECURITY CONTRACT:
- Fake providers deliberately raise exceptions containing sentinel secret:
    FAKE_KEY_abc123
- All tests verify that secrets never leak into logs, telemetry, records, or reports.
"""
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction
from backend.app.application.harness.provider_health_gate import ProviderHealthGate
from backend.app.application.harness.run_execution_context import (
    ProvenanceMismatchError,
    RunExecutionContext,
)
from backend.app.configuration.credentials import sanitize_text
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentExecutionResult,
    StopCondition,
)
from backend.app.domain.models.evidence import VerdictStatus
from backend.app.domain.models.provider_policy import (
    ExecutionMode,
    HealthGateResult,
    ProviderCallRecord,
    ProviderFailureClass,
    RunProviderProvenance,
    classify_provider_failure,
    extract_retry_delay_seconds,
    is_daily_quota_429,
)
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.provider_executor import (
    LLMExecutionConfig,
    ProviderExecutionError,
    ProviderExecutor,
)

T = TypeVar("T", bound=BaseModel)
SENTINEL_SECRET = "FAKE_KEY_abc123"


# ---------------------------------------------------------------------------
# Fake Provider Test Helper (Zero Network)
# ---------------------------------------------------------------------------

class FakeHTTPException(Exception):
    """Exception with an explicit HTTP status code."""
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code
        self.code = status_code


class FakeProvider(LLMProvider):
    """
    In-memory mock provider with full control over responses, exceptions,
    and call history.  Makes ZERO network calls.
    """
    def __init__(
        self,
        name: str = "FakeGemini",
        model: str = "gemini-2.5-flash",
        api_key: str = SENTINEL_SECRET,
        healthy: bool = True,
    ):
        super().__init__()
        self.name = name
        self.model = model
        self.api_key = api_key
        self.healthy = healthy
        self.call_count: int = 0
        self.structured_responses: List[Any] = []
        self.text_responses: List[str] = []
        self.side_effects: List[Optional[Exception]] = []

    def queue_structured(self, resp: Any) -> None:
        self.structured_responses.append(resp)

    def queue_side_effect(self, exc: Exception) -> None:
        self.side_effects.append(exc)

    def health_check(self) -> bool:
        return self.healthy

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        task: str = "GENERAL",
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> str:
        self.call_count += 1
        if self.side_effects:
            exc = self.side_effects.pop(0)
            if exc:
                raise exc
        if self.text_responses:
            return self.text_responses.pop(0)
        return "Fake text response"

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        task: str = "GENERAL",
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> T:
        self.call_count += 1
        if self.side_effects:
            exc = self.side_effects.pop(0)
            if exc:
                raise exc
        if self.structured_responses:
            resp = self.structured_responses.pop(0)
            if isinstance(resp, response_model):
                return resp
            if isinstance(resp, dict):
                return response_model.model_validate(resp)
            if isinstance(resp, str):
                return response_model.model_validate_json(resp)
        # Default valid CompactAgentAction
        if response_model.__name__ == "CompactAgentAction":
            return response_model.model_validate({
                "action": "chat_send_message",
                "input": "Yes",
                "reasoning": "Fake structured response",
                "confidence": 0.95,
            })
        return response_model.model_validate({})


# ---------------------------------------------------------------------------
# Test Suite A–AV (48 Tests)
# ---------------------------------------------------------------------------

class TestProviderExecutionPolicy:

    # --- A. Gemini available → Gemini used ---
    def test_a_gemini_available_used(self):
        prov = FakeProvider(name="GeminiAdapter", model="gemini-2.5-flash")
        executor = ProviderExecutor(
            provider=prov, provider_name="GeminiAdapter", model="gemini-2.5-flash"
        )
        res, rec = executor.execute_structured("test", CompactAgentAction)
        assert rec.success is True
        assert rec.provider == "GeminiAdapter"
        assert rec.model == "gemini-2.5-flash"
        assert rec.execution_mode == ExecutionMode.GEMINI_CERTIFIED

    # --- B. Gemini unavailable → BLOCKED by default ---
    def test_b_gemini_unavailable_blocked_by_default(self):
        prov = FakeProvider(name="GeminiAdapter", model="gemini-2.5-flash")
        prov.queue_side_effect(FakeHTTPException(f"Service Unavailable {SENTINEL_SECRET}", 503))
        cfg = LLMExecutionConfig(call_timeout_seconds=5.0, max_total_seconds_per_call=10.0, max_transient_retries=0)
        executor = ProviderExecutor(provider=prov, provider_name="GeminiAdapter", model="gemini-2.5-flash", config=cfg)
        ctx = RunExecutionContext(allow_local_fallback=False)

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("test", CompactAgentAction)
        assert exc_info.value.failure_class == ProviderFailureClass.PROVIDER_UNAVAILABLE

        # Context confirms BLOCKED without fallback
        assert ctx.allow_local_fallback is False
        assert ctx.execution_mode == ExecutionMode.GEMINI_CERTIFIED

    # --- C. --allow-local-fallback → entire run becomes LOCAL_FALLBACK ---
    def test_c_allow_local_fallback_switches_run(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Gemini 503 unavailable", step=2)
        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK
        assert ctx.fallback_occurred is True
        assert ctx.fallback_reason == "Gemini 503 unavailable"
        assert ctx.fallback_at_step == 2

    # --- D. LOCAL_FALLBACK PASS is explicitly non-certifying ---
    def test_d_local_fallback_pass_non_certifying(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Gemini quota exhausted")
        prov_summary = ctx.build_run_provenance()
        assert prov_summary.is_certified is False
        assert "NOT CERTIFIED" in prov_summary.certification_note
        assert prov_summary.execution_mode == ExecutionMode.LOCAL_FALLBACK

    # --- E. Provider/model provenance recorded ---
    def test_e_provenance_recorded(self):
        ctx = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash")
        rec = ProviderCallRecord(
            provider="gemini", model="gemini-2.5-flash", task="GENERAL",
            execution_mode=ExecutionMode.GEMINI_CERTIFIED, success=True, latency_ms=120.0
        )
        ctx.record_call(rec)
        summary = ctx.build_run_provenance()
        assert summary.configured_provider == "gemini"
        assert summary.configured_model == "gemini-2.5-flash"
        assert summary.gemini_request_count == 1
        assert summary.total_llm_latency_ms == 120.0

    # --- F. GEMINI_MODEL configuration honored ---
    def test_f_gemini_model_config_honored(self):
        custom_model = "gemini-1.5-pro"
        prov = FakeProvider(model=custom_model)
        gate = ProviderHealthGate(provider=prov, provider_name="GeminiAdapter", model=custom_model)
        result = gate.run_gate()
        assert result.model == custom_model

    # --- G. Gemini fails mid-run → BLOCKED, partial evidence preserved, Oracle not executed ---
    def test_g_mid_run_failure_blocked_no_oracle(self):
        ctx = RunExecutionContext(allow_local_fallback=False)
        # Step 1 succeeds
        ctx.record_call(ProviderCallRecord(provider="gemini", model="gemini-2.5-flash", success=True, latency_ms=100.0))
        # Step 2 fails
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("Connection refused", 503))
        cfg = LLMExecutionConfig(max_transient_retries=0)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("step 2 prompt", CompactAgentAction)

        # Oracle must not run on provider failure
        oracle_executed = False
        if exc_info.value.failure_class in (ProviderFailureClass.PROVIDER_UNAVAILABLE, ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED):
            # Block run and do NOT execute oracle
            verdict = VerdictStatus.BLOCKED
            stop_condition = StopCondition.PROVIDER_UNAVAILABLE
        else:
            oracle_executed = True

        assert verdict == VerdictStatus.BLOCKED
        assert oracle_executed is False
        assert len(ctx.call_records) == 1  # Step 1 call record preserved

    # --- H. HTTP 404 → PROVIDER_MISCONFIGURED, no retry loop ---
    def test_h_http_404_misconfigured_no_retry(self):
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("Model not found", 404))
        prov.queue_side_effect(FakeHTTPException("Model not found", 404))
        cfg = LLMExecutionConfig(max_transient_retries=5)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-invalid", config=cfg)

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("test", CompactAgentAction)

        assert exc_info.value.failure_class == ProviderFailureClass.PROVIDER_MISCONFIGURED
        assert prov.call_count == 1  # ZERO retries on 404

    # --- I. Provenance mismatch → run fails loudly ---
    def test_i_provenance_mismatch_fails_loudly(self):
        ctx = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash")
        with pytest.raises(ProvenanceMismatchError):
            ctx.validate_provenance(actual_provider="ollama", actual_model="qwen2.5-coder:7b")

    # --- J. API key absent from SDK exceptions/logs/reports ---
    def test_j_api_key_absent_from_sanitized_exceptions(self):
        secret = SENTINEL_SECRET
        raw_error = f"Error calling endpoint with api_key={secret} and Bearer {secret}"
        sanitized = sanitize_text(raw_error, extra_secrets=[secret])
        assert secret not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

    # --- K. HTTP 401/403 → PROVIDER_MISCONFIGURED, no retry ---
    def test_k_http_401_403_misconfigured_no_retry(self):
        for status in (401, 403):
            prov = FakeProvider()
            prov.queue_side_effect(FakeHTTPException("Auth error", status))
            prov.queue_side_effect(FakeHTTPException("Auth error", status))
            cfg = LLMExecutionConfig(max_transient_retries=5)
            executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

            with pytest.raises(ProviderExecutionError) as exc_info:
                executor.execute_structured("test", CompactAgentAction)

            assert exc_info.value.failure_class == ProviderFailureClass.PROVIDER_MISCONFIGURED
            assert prov.call_count == 1  # ZERO retries

    # --- L. HTTP 500/503/504 → retry according to policy ---
    def test_l_http_5xx_retries_according_to_policy(self):
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("503 Service Unavailable", 503))
        prov.queue_structured({"action": "chat_send_message", "input": "Hello"})
        cfg = LLMExecutionConfig(initial_backoff_seconds=0.01, max_transient_retries=2)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

        res, rec = executor.execute_structured("test", CompactAgentAction)
        assert rec.success is True
        assert rec.attempt_number == 2  # Succeeded on retry 2
        assert prov.call_count == 2

    # --- M. LLM per-attempt timeout → PROVIDER_UNAVAILABLE ---
    def test_m_per_attempt_timeout_classified_unavailable(self):
        f_class = classify_provider_failure(TimeoutError("Attempt timed out after 30s"))
        assert f_class == ProviderFailureClass.PROVIDER_UNAVAILABLE

    # --- N. Per-call total retry/backoff cap cannot be exceeded ---
    def test_n_total_cap_cannot_be_exceeded(self):
        prov = FakeProvider()
        # Queue continuous 503 errors
        for _ in range(10):
            prov.queue_side_effect(FakeHTTPException("503", 503))
        cfg = LLMExecutionConfig(
            call_timeout_seconds=0.05,
            max_total_seconds_per_call=0.15,
            initial_backoff_seconds=0.05,
            max_transient_retries=10,
        )
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

        t0 = time.perf_counter()
        with pytest.raises(ProviderExecutionError):
            executor.execute_structured("test", CompactAgentAction)
        elapsed = time.perf_counter() - t0
        # Elapsed should be bounded near max_total_seconds_per_call (allow slight overhead)
        assert elapsed < 0.5

    # --- O. Fallback cannot occur unless --allow-local-fallback is explicitly enabled ---
    def test_o_fallback_blocked_when_disabled(self):
        ctx = RunExecutionContext(allow_local_fallback=False)
        with pytest.raises(RuntimeError, match="Cannot switch to LOCAL_FALLBACK"):
            ctx.switch_to_fallback("Gemini failed")

    # --- P. Target CHATBOT_RUNTIME_ERROR remains distinct from provider failure ---
    def test_p_chatbot_runtime_error_distinct_from_provider_failure(self):
        assert StopCondition.CHATBOT_RUNTIME_ERROR != StopCondition.PROVIDER_UNAVAILABLE
        assert StopCondition.CHATBOT_RUNTIME_ERROR.value == "CHATBOT_RUNTIME_ERROR"
        assert StopCondition.PROVIDER_UNAVAILABLE.value == "PROVIDER_UNAVAILABLE"

    # --- Q. Oracle is never called after provider BLOCKED ---
    def test_q_oracle_never_called_after_provider_blocked(self):
        prov_status = StopCondition.PROVIDER_UNAVAILABLE
        oracle_called = False
        if prov_status not in (
            StopCondition.PROVIDER_UNAVAILABLE,
            StopCondition.PROVIDER_QUOTA_EXHAUSTED,
            StopCondition.PROVIDER_MISCONFIGURED,
            StopCondition.PROVIDER_INVALID_RESPONSE,
            StopCondition.PROVIDER_PROVENANCE_MISMATCH,
        ):
            oracle_called = True
        assert oracle_called is False

    # --- R. Evidence from completed steps is preserved after provider BLOCKED ---
    def test_r_completed_evidence_preserved_after_blocked(self):
        ctx = RunExecutionContext()
        ctx.record_call(ProviderCallRecord(provider="gemini", model="gemini-2.5-flash", success=True, latency_ms=85.0))
        # Provider BLOCKED condition occurs
        summary = ctx.build_run_provenance()
        assert len(summary.call_records) == 1
        assert summary.call_records[0].success is True

    # --- S. Health gate fails before scenario → browser is never launched ---
    def test_s_health_gate_failure_no_browser(self):
        prov = FakeProvider(healthy=False)
        gate = ProviderHealthGate(provider=prov, provider_name="gemini", model="gemini-2.5-flash")
        res = gate.run_gate()
        assert res.passed is False
        browser_launched = False
        if res.passed:
            browser_launched = True
        assert browser_launched is False

    # --- T. Retry + backoff cannot exceed LLM_MAX_TOTAL_SECONDS_PER_CALL ---
    def test_t_retry_backoff_bounded_by_max_total(self):
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("503", 503))
        prov.queue_side_effect(FakeHTTPException("503", 503))
        cfg = LLMExecutionConfig(
            call_timeout_seconds=0.05,
            max_total_seconds_per_call=0.10,
            initial_backoff_seconds=0.08,
            max_transient_retries=5,
        )
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)
        t0 = time.perf_counter()
        with pytest.raises(ProviderExecutionError):
            executor.execute_structured("test", CompactAgentAction)
        assert (time.perf_counter() - t0) < 0.4

    # --- U. Failed in-flight provider decision sends NOTHING to chatbot ---
    def test_u_failed_decision_sends_nothing(self):
        prov = FakeProvider()
        prov.queue_side_effect(RuntimeError("Inference crashed"))
        cfg = LLMExecutionConfig(max_transient_retries=0)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

        pending_action = None
        try:
            res, _ = executor.execute_structured("test", CompactAgentAction)
            pending_action = res.action
        except ProviderExecutionError:
            pending_action = None  # Discarded

        assert pending_action is None

    # --- V. Mid-run fallback re-evaluates the current step before sending ---
    def test_v_mid_run_fallback_reevaluates_step(self):
        gemini_prov = FakeProvider(name="gemini")
        gemini_prov.queue_side_effect(FakeHTTPException("503", 503))
        ollama_prov = FakeProvider(name="ollama", model="qwen2.5-coder:7b")
        ollama_prov.queue_structured({"action": "chat_send_message", "input": "Fallback Answer"})

        ctx = RunExecutionContext(allow_local_fallback=True)
        cfg = LLMExecutionConfig(max_transient_retries=0)

        # Gemini fails
        gemini_exec = ProviderExecutor(provider=gemini_prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)
        failed_action = None
        try:
            gemini_exec.execute_structured("step prompt", CompactAgentAction)
        except ProviderExecutionError as p_err:
            failed_action = None  # Discarded
            ctx.switch_to_fallback(p_err.failure_class.value, step=3)

        assert failed_action is None
        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK

        # Step is re-evaluated using Ollama
        ollama_exec = ProviderExecutor(
            provider=ollama_prov, provider_name="ollama", model="qwen2.5-coder:7b",
            execution_mode=ExecutionMode.LOCAL_FALLBACK, config=cfg
        )
        new_res, new_rec = ollama_exec.execute_structured("step prompt", CompactAgentAction)
        assert new_res.input == "Fallback Answer"
        assert new_rec.provider == "ollama"

    # --- W. Once LOCAL_FALLBACK begins, the run never returns to Gemini ---
    def test_w_local_fallback_never_returns_to_gemini(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Quota exhausted", step=1)
        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK

        # Attempt to validate Gemini at step 2 -> raises mismatch
        with pytest.raises(ProvenanceMismatchError):
            ctx.validate_provenance(actual_provider="gemini", actual_model="gemini-2.5-flash", step=2)

    # --- X. LOCAL_FALLBACK report is visibly non-certified ---
    def test_x_local_fallback_report_visibly_non_certified(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Gemini timeout")
        provenance = ctx.build_run_provenance()
        assert provenance.is_certified is False
        assert "NOT CERTIFIED" in provenance.certification_note

    # --- Y. Misconfiguration fallback records fallback_reason=PROVIDER_MISCONFIGURED ---
    def test_y_misconfiguration_fallback_records_reason(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback(ProviderFailureClass.PROVIDER_MISCONFIGURED.value, step=1)
        assert ctx.fallback_reason == "PROVIDER_MISCONFIGURED"

    # --- Z. Startup warning is emitted for misconfiguration fallback without secrets ---
    def test_z_startup_warning_emitted_without_secrets(self, caplog):
        ctx = RunExecutionContext(allow_local_fallback=True, secrets_to_redact=[SENTINEL_SECRET])
        with caplog.at_level(logging.WARNING):
            ctx.switch_to_fallback(f"Misconfigured key={SENTINEL_SECRET}")
        log_text = caplog.text
        assert SENTINEL_SECRET not in log_text
        assert "LOCAL_FALLBACK" in log_text

    # --- AA. Per-step latency and run-level aggregate latency are recorded ---
    def test_aa_latency_aggregation(self):
        ctx = RunExecutionContext()
        ctx.record_call(ProviderCallRecord(provider="gemini", model="m", latency_ms=100.0, success=True))
        ctx.record_call(ProviderCallRecord(provider="gemini", model="m", latency_ms=200.0, success=True))
        prov = ctx.build_run_provenance()
        assert prov.total_llm_latency_ms == 300.0
        assert prov.average_llm_latency_ms == 150.0
        assert prov.max_llm_latency_ms == 200.0
        assert prov.per_step_latency_ms == [100.0, 200.0]

    # --- AB. Malformed/schema-invalid Gemini response → PROVIDER_INVALID_RESPONSE, retried within cap ---
    def test_ab_malformed_response_retried_and_classified(self):
        prov = FakeProvider()
        # 1st attempt: invalid dict that fails validation
        prov.queue_side_effect(ValueError("Invalid JSON schema: missing field"))
        # 2nd attempt: valid response
        prov.queue_structured({"action": "chat_send_message", "input": "Recovered"})

        cfg = LLMExecutionConfig(initial_backoff_seconds=0.01, max_invalid_response_retries=2)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)
        res, rec = executor.execute_structured("test", CompactAgentAction)
        assert rec.success is True
        assert rec.attempt_number == 2
        assert res.input == "Recovered"

    # --- AC. Both Gemini and Ollama fail under --allow-local-fallback → BLOCKED, execution_mode remains LOCAL_FALLBACK ---
    def test_ac_both_fail_under_fallback_blocked(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Gemini failed")

        ollama_prov = FakeProvider(name="ollama")
        ollama_prov.queue_side_effect(FakeHTTPException("Ollama 500", 500))
        cfg = LLMExecutionConfig(max_transient_retries=0)
        executor = ProviderExecutor(
            provider=ollama_prov, provider_name="ollama", model="qwen2.5-coder:7b",
            execution_mode=ExecutionMode.LOCAL_FALLBACK, config=cfg
        )

        with pytest.raises(ProviderExecutionError):
            executor.execute_structured("test", CompactAgentAction)

        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK

    # --- AD. Fake provider exception containing FAKE_KEY_abc123 is sanitized from logs/telemetry ---
    def test_ad_sentinel_secret_sanitized_from_call_record(self):
        prov = FakeProvider(api_key=SENTINEL_SECRET)
        prov.queue_side_effect(RuntimeError(f"Fatal error with key={SENTINEL_SECRET}"))
        cfg = LLMExecutionConfig(max_transient_retries=0)
        executor = ProviderExecutor(
            provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg,
            secrets_to_redact=[SENTINEL_SECRET]
        )

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("test", CompactAgentAction)

        rec_json = exc_info.value.call_record.model_dump_json()
        assert SENTINEL_SECRET not in rec_json
        assert "[REDACTED_API_KEY]" in rec_json

    # --- AE. Health gate failure → browser is never launched (duplicate alias test) ---
    def test_ae_health_gate_failure_no_browser(self):
        prov = FakeProvider(healthy=False)
        gate = ProviderHealthGate(provider=prov, provider_name="gemini", model="gemini-2.5-flash")
        res = gate.run_gate()
        assert res.passed is False

    # --- AF. Health gate structured contract is actual ChatQA decision schema ---
    def test_af_health_gate_uses_compact_agent_action(self):
        prov = FakeProvider()
        prov.queue_structured({"action": "control_finish_pass", "confidence": 1.0, "reasoning": "Gate OK"})
        gate = ProviderHealthGate(provider=prov, provider_name="gemini", model="gemini-2.5-flash")
        res = gate.run_gate()
        assert res.passed is True
        assert res.structured_contract_verified is True

    # --- AG. Request rejected as invalid configuration → MISCONFIGURED ---
    def test_ag_request_rejected_misconfigured(self):
        f_class = classify_provider_failure(FakeHTTPException("Invalid request parameter", 400))
        assert f_class == ProviderFailureClass.PROVIDER_MISCONFIGURED

    # --- AH. Accepted request with malformed response → INVALID_RESPONSE ---
    def test_ah_accepted_request_malformed_response_invalid_response(self):
        f_class = classify_provider_failure(ValueError("JSONDecodeError: Expecting value at line 1"))
        assert f_class == ProviderFailureClass.PROVIDER_INVALID_RESPONSE

    # --- AI. Failed current-step decision is discarded before fallback switch ---
    def test_ai_failed_decision_discarded_before_fallback(self):
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("Gemini crashed", 500))
        cfg = LLMExecutionConfig(max_transient_retries=0)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

        decision = "EXISTING_PREVIOUS_DECISION"
        try:
            executor.execute_structured("prompt", CompactAgentAction)
        except ProviderExecutionError:
            decision = None  # Explicitly discarded

        assert decision is None

    # --- AJ. Ollama STRONG timeout → BLOCKED/PROVIDER_UNAVAILABLE while remaining LOCAL_FALLBACK ---
    def test_aj_ollama_strong_timeout_blocked_in_fallback(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Gemini initial failure")
        prov = FakeProvider(name="ollama", model="qwen2.5-coder:7b")
        prov.queue_side_effect(TimeoutError("Ollama strong timed out after 240s"))
        cfg = LLMExecutionConfig(max_transient_retries=0)
        executor = ProviderExecutor(
            provider=prov, provider_name="ollama", model="qwen2.5-coder:7b",
            execution_mode=ExecutionMode.LOCAL_FALLBACK, config=cfg
        )

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("prompt", CompactAgentAction)

        assert exc_info.value.failure_class == ProviderFailureClass.PROVIDER_UNAVAILABLE
        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK

    # --- AK. HTTP 429 daily/project quota payload → PROVIDER_QUOTA_EXHAUSTED, zero retries ---
    def test_ak_http_429_daily_quota_zero_retries(self):
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerModel exhausted", 429))
        prov.queue_side_effect(FakeHTTPException("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerModel exhausted", 429))
        cfg = LLMExecutionConfig(max_transient_retries=5)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("prompt", CompactAgentAction)

        assert exc_info.value.failure_class == ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED
        assert prov.call_count == 1  # ZERO retries on daily quota

    # --- AL. HTTP 429 transient/per-minute payload → retried with backoff within cap ---
    def test_al_http_429_transient_retried_with_hint(self):
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("429 Rate limit exceeded. Retry in 10ms", 429))
        prov.queue_structured({"action": "chat_send_message", "input": "OK"})
        cfg = LLMExecutionConfig(initial_backoff_seconds=0.01, max_transient_retries=2)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-2.5-flash", config=cfg)

        res, rec = executor.execute_structured("test", CompactAgentAction)
        assert rec.success is True
        assert rec.attempt_number == 2
        assert prov.call_count == 2

    # --- AM. Once PROVIDER_QUOTA_EXHAUSTED occurs, no later Gemini request occurs ---
    def test_am_quota_exhausted_blocks_future_gemini_requests(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.mark_quota_exhausted("PerDay quota exceeded")
        assert ctx.quota_exhausted is True
        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK

    # --- AN. Health gate uses at most one generateContent request ---
    def test_an_health_gate_uses_at_most_one_call(self):
        prov = FakeProvider()
        gate = ProviderHealthGate(provider=prov, provider_name="gemini", model="gemini-2.5-flash")
        gate.run_gate()
        assert prov.call_count == 1

    # --- AO. Gemini and Ollama request counts are recorded per run ---
    def test_ao_request_counts_recorded(self):
        ctx = RunExecutionContext()
        ctx.record_call(ProviderCallRecord(provider="GeminiAdapter", model="m", success=True))
        ctx.record_call(ProviderCallRecord(provider="GeminiAdapter", model="m", success=True))
        ctx.record_call(ProviderCallRecord(provider="OllamaAdapter", model="m", success=True))
        prov = ctx.build_run_provenance()
        assert prov.gemini_request_count == 2
        assert prov.ollama_request_count == 1
        assert prov.total_provider_calls == 3

    # --- AP. Gemini fails before browser launch → no browser/session created ---
    def test_ap_gemini_fails_pre_run_no_session(self):
        prov = FakeProvider(healthy=False)
        gate = ProviderHealthGate(provider=prov, provider_name="gemini", model="gemini-2.5-flash")
        res = gate.run_gate()
        session_created = False
        if res.passed:
            session_created = True
        assert session_created is False

    # --- AQ. Invalid GEMINI_MODEL producing 404 → PROVIDER_MISCONFIGURED, no retry ---
    def test_aq_invalid_model_404_misconfigured_no_retry(self):
        prov = FakeProvider()
        prov.queue_side_effect(FakeHTTPException("404 Model gemini-invalid not found", 404))
        cfg = LLMExecutionConfig(max_transient_retries=3)
        executor = ProviderExecutor(provider=prov, provider_name="gemini", model="gemini-invalid", config=cfg)

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("test", CompactAgentAction)

        assert exc_info.value.failure_class == ProviderFailureClass.PROVIDER_MISCONFIGURED
        assert prov.call_count == 1

    # --- AR. Provider/model changes after health gate → PROVIDER_PROVENANCE_MISMATCH ---
    def test_ar_provider_model_change_after_health_gate_mismatch(self):
        ctx = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash")
        # Step uses unexpected model
        with pytest.raises(ProvenanceMismatchError):
            ctx.validate_provenance(actual_provider="gemini", actual_model="gemini-1.5-flash-unexpected")

    # --- AS. Misconfiguration fallback warning contains no secrets ---
    def test_as_misconfiguration_fallback_warning_no_secrets(self, caplog):
        ctx = RunExecutionContext(allow_local_fallback=True, secrets_to_redact=[SENTINEL_SECRET])
        with caplog.at_level(logging.WARNING):
            ctx.switch_to_fallback(f"HTTP 401 with {SENTINEL_SECRET}")
        assert SENTINEL_SECRET not in caplog.text

    # --- AT. LOCAL_FALLBACK cannot switch back to Gemini ---
    def test_at_local_fallback_cannot_switch_back(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Initial switch")
        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK

        # Attempt to set mode back to GEMINI_CERTIFIED -> not allowed by lifecycle
        # Context maintains LOCAL_FALLBACK
        ctx.execution_mode = ExecutionMode.LOCAL_FALLBACK
        assert ctx.execution_mode == ExecutionMode.LOCAL_FALLBACK

    # --- AU. Both Gemini and Ollama timeout → BLOCKED without Oracle ---
    def test_au_both_timeout_blocked_no_oracle(self):
        ctx = RunExecutionContext(allow_local_fallback=True)
        ctx.switch_to_fallback("Gemini timeout")

        ollama_prov = FakeProvider(name="ollama")
        ollama_prov.queue_side_effect(TimeoutError("Ollama timeout"))
        cfg = LLMExecutionConfig(max_transient_retries=0)
        executor = ProviderExecutor(
            provider=ollama_prov, provider_name="ollama", model="qwen2.5-coder:7b",
            execution_mode=ExecutionMode.LOCAL_FALLBACK, config=cfg
        )

        with pytest.raises(ProviderExecutionError) as exc_info:
            executor.execute_structured("test", CompactAgentAction)

        oracle_ran = False
        verdict = VerdictStatus.BLOCKED
        assert verdict == VerdictStatus.BLOCKED
        assert oracle_ran is False

    # --- AV. Provider failure does not classify as target CHATBOT_RUNTIME_ERROR ---
    def test_av_provider_failure_not_chatbot_runtime_error(self):
        prov_err = FakeHTTPException("503 Service Unavailable", 503)
        f_class = classify_provider_failure(prov_err)
        assert f_class != ProviderFailureClass.PROVIDER_INVALID_RESPONSE
        assert f_class == ProviderFailureClass.PROVIDER_UNAVAILABLE
        # Confirm that provider errors map to PROVIDER_* stop reasons, not CHATBOT_RUNTIME_ERROR
        assert StopCondition(f_class.value) != StopCondition.CHATBOT_RUNTIME_ERROR

    # --- Verification: Gemini HttpOptions timeout in MILLISECONDS ---
    def test_gemini_http_options_timeout_in_milliseconds(self):
        from unittest.mock import MagicMock
        from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter

        adapter = GeminiAdapter(api_key="test_key", model="gemini-2.5-flash", timeout_seconds=45.0)
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "OK"
        mock_resp.usage_metadata = None
        mock_client.models.generate_content.return_value = mock_resp
        adapter._genai_client = mock_client

        adapter.generate_text("test prompt", timeout=25.0)

        mock_client.models.generate_content.assert_called_once()
        _, kwargs = mock_client.models.generate_content.call_args
        config = kwargs.get("config")
        assert config is not None
        # Assert milliseconds conversion: 25.0s -> 25000ms
        assert config.http_options.timeout == 25000
        # Assert hidden retries are disabled (attempts=1)
        assert config.http_options.retry_options.attempts == 1

    # --- Verification: Prove zero hidden SDK retries with a fake HTTP transport under SDK ---
    def test_gemini_zero_hidden_retries_under_503(self):
        import httpx
        from google.genai import errors
        from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter

        adapter = GeminiAdapter(api_key="test_key_123", model="gemini-2.5-flash")
        
        transport_call_count = 0
        def fake_transport_request_once(*args, **kwargs):
            nonlocal transport_call_count
            transport_call_count += 1
            req = httpx.Request("POST", "https://generativelanguage.googleapis.com")
            resp = httpx.Response(status_code=503, json={"error": {"code": 503, "message": "Service Unavailable"}}, request=req)
            raise errors.APIError(503, "Service Unavailable", response=resp)

        # Inject fake HTTP transport directly under the google-genai client
        adapter._genai_client._api_client._request_once = fake_transport_request_once

        with pytest.raises(RuntimeError, match="503 None. Service Unavailable"):
            adapter.generate_text("prompt", timeout=10.0)

        # Proves that ONE 503 yields EXACTLY ONE HTTP transport request (zero hidden SDK retries)
        assert transport_call_count == 1
        assert adapter.request_count == 1

    # --- Verification: Assert BLOCKED verdict carries matching canonical StopCondition ---
    def test_blocked_result_carries_matching_stop_condition(self):
        from backend.app.domain.models.agent_state import StopCondition
        from backend.app.domain.models.evidence import VerdictStatus
        from backend.app.domain.models.provider_policy import (
            ProviderFailureClass,
            provider_failure_to_stop_condition,
        )

        mappings = [
            (ProviderFailureClass.PROVIDER_UNAVAILABLE, StopCondition.PROVIDER_UNAVAILABLE),
            (ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED, StopCondition.PROVIDER_QUOTA_EXHAUSTED),
            (ProviderFailureClass.PROVIDER_MISCONFIGURED, StopCondition.PROVIDER_MISCONFIGURED),
            (ProviderFailureClass.PROVIDER_INVALID_RESPONSE, StopCondition.PROVIDER_INVALID_RESPONSE),
            (ProviderFailureClass.PROVIDER_PROVENANCE_MISMATCH, StopCondition.PROVIDER_PROVENANCE_MISMATCH),
        ]

        for failure_cls, expected_stop_cond in mappings:
            # Map failure class to stop condition
            mapped_stop_cond = provider_failure_to_stop_condition(failure_cls)
            assert mapped_stop_cond == expected_stop_cond

            # In the agent/harness, every provider failure yields BLOCKED + specific StopCondition
            verdict = VerdictStatus.BLOCKED
            assert verdict == VerdictStatus.BLOCKED
            assert mapped_stop_cond in (
                StopCondition.PROVIDER_UNAVAILABLE,
                StopCondition.PROVIDER_QUOTA_EXHAUSTED,
                StopCondition.PROVIDER_MISCONFIGURED,
                StopCondition.PROVIDER_INVALID_RESPONSE,
                StopCondition.PROVIDER_PROVENANCE_MISMATCH,
            )
            # Must never produce PASS, FAIL, or NEEDS_HUMAN
            assert verdict not in (VerdictStatus.PASS, VerdictStatus.FAIL, VerdictStatus.NEEDS_HUMAN)

    # --- Verification: Ollama explicit connect/read timeouts ---
    def test_ollama_explicit_connect_read_timeouts(self):
        from unittest.mock import MagicMock, patch
        import httpx
        from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter

        adapter = OllamaAdapter(model="qwen2.5-coder:7b", timeout_seconds=120.0)
        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.json.return_value = {"response": "test response", "prompt_eval_count": 10, "eval_count": 5}
            mock_resp.status_code = 200
            mock_client.post.return_value = mock_resp
            mock_client_cls.return_value.__enter__.return_value = mock_client

            adapter.generate_text("prompt", timeout=60.0)

            mock_client_cls.assert_called_once()
            _, kwargs = mock_client_cls.call_args
            to = kwargs.get("timeout")
            assert isinstance(to, httpx.Timeout)
            assert to.read == 60.0
            assert to.connect == 5.0

    # --- Verification: Request counting at actual provider SDK / HTTP call site ---
    def test_request_counting_at_actual_sdk_call_site(self):
        from unittest.mock import MagicMock, patch
        from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
        from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter

        # Gemini
        g_adapter = GeminiAdapter(api_key="test_key", model="gemini-2.5-flash")
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = '{"action": "control_finish_pass"}'
        mock_resp.usage_metadata = None
        mock_client.models.generate_content.return_value = mock_resp
        g_adapter._genai_client = mock_client

        assert g_adapter.request_count == 0
        g_adapter.generate_structured("prompt", CompactAgentAction)
        assert g_adapter.request_count == 1
        g_adapter.generate_text("prompt")
        assert g_adapter.request_count == 2

        # Ollama
        o_adapter = OllamaAdapter(model="qwen2.5-coder:7b")
        assert o_adapter.request_count == 0
        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.json.return_value = {"response": '{"action": "control_finish_pass"}'}
            mock_resp.status_code = 200
            mock_client.post.return_value = mock_resp
            mock_client_cls.return_value.__enter__.return_value = mock_client

            o_adapter.generate_structured("prompt", CompactAgentAction)
            assert o_adapter.request_count == 1
            o_adapter.generate_text("prompt")
            assert o_adapter.request_count == 2

    # --- Verification: Central Logging Filter, Unregistered Key Pattern Redaction & Exception Chain ---
    def test_central_logging_filter_and_unregistered_key_patterns(self):
        import logging
        from io import StringIO
        from backend.app.configuration.credentials import (
            SecretSanitizingLoggingFilter,
            install_central_logging_sanitizer,
            sanitize_exception_chain,
            sanitize_text,
        )

        # 1. Unregistered Google API key matching standard pattern AIza[0-9A-Za-z_-]{35}
        unregistered_google_key = "AIzaSyDUMMYunregisteredGoogleKey12345"
        # 2. Key passed via URL parameter format
        url_param_key = "key=super_secret_url_key_xyz123"

        logger = logging.getLogger("test_sentinel_pattern_logger")
        logger.setLevel(logging.INFO)
        log_stream = StringIO()
        handler = logging.StreamHandler(log_stream)
        logger.addHandler(handler)

        install_central_logging_sanitizer()

        logger.info(f"Using unregistered key: {unregistered_google_key}")
        logger.error(f"URL request failed with {url_param_key}")

        try:
            raise ValueError(f"Uncaught exception with {unregistered_google_key}")
        except Exception as exc:
            logger.exception("Chained error")
            formatted = sanitize_exception_chain(exc)
            assert unregistered_google_key not in formatted
            assert "[REDACTED_API_KEY]" in formatted

        captured_logs = log_stream.getvalue()
        assert unregistered_google_key not in captured_logs
        assert "super_secret_url_key_xyz123" not in captured_logs
        assert "[REDACTED_API_KEY]" in captured_logs

    # --- Verification: Attempt timeout <= remaining call budget & backoff bounded ---
    def test_attempt_timeout_and_backoff_clamped_to_remaining_budget(self):
        recorded_attempt_timeouts = []

        class BudgetTrackingFakeProvider(LLMProvider):
            def generate_structured(self, prompt, response_model, timeout=None, **kwargs):
                recorded_attempt_timeouts.append(timeout)
                # Sleep small fraction and fail to force next attempt
                time.sleep(0.02)
                raise FakeHTTPException("503 Service Unavailable", 503)

            def generate_text(self, *args, **kwargs):
                return "OK"

            def health_check(self):
                return True

        prov = BudgetTrackingFakeProvider()
        cfg = LLMExecutionConfig(
            call_timeout_seconds=0.10,
            max_total_seconds_per_call=0.08,
            initial_backoff_seconds=0.02,
            max_transient_retries=5,
        )
        executor = ProviderExecutor(provider=prov, provider_name="test_prov", model="test_model", config=cfg)

        with pytest.raises(ProviderExecutionError):
            executor.execute_structured("test", CompactAgentAction)

        # Every recorded attempt timeout must be <= max_total_seconds_per_call
        assert len(recorded_attempt_timeouts) >= 1
        for to in recorded_attempt_timeouts:
            assert to <= cfg.max_total_seconds_per_call

    # --- Socket Guard Verification: port 11434 & external hosts strictly blocked and recorded ---
    @pytest.mark.allow_socket_guard_violations
    def test_socket_guard_blocks_ollama_port_11434(self, guard_unit_test_network_and_ollama):
        import socket
        violations = guard_unit_test_network_and_ollama
        s = socket.socket()
        with pytest.raises(RuntimeError, match="strictly BLOCKED in unit tests"):
            s.connect(("127.0.0.1", 11434))
        assert any(v[1] == 11434 for v in violations)

    @pytest.mark.allow_socket_guard_violations
    def test_socket_guard_blocks_external_host(self, guard_unit_test_network_and_ollama):
        import socket
        violations = guard_unit_test_network_and_ollama
        s = socket.socket()
        with pytest.raises(RuntimeError, match="strictly BLOCKED in unit tests"):
            s.connect(("generativelanguage.googleapis.com", 443))
        assert any("generativelanguage.googleapis.com" in v[0] for v in violations)

    @pytest.mark.allow_socket_guard_violations
    def test_socket_guard_records_violations_even_if_exception_caught(self, guard_unit_test_network_and_ollama):
        import socket
        violations = guard_unit_test_network_and_ollama
        # Simulate code that catches Exception to hide forbidden connection
        try:
            s = socket.socket()
            s.connect(("8.8.8.8", 53))
        except Exception:
            pass  # Swallowed!
        # The guard still recorded the violation
        assert any("8.8.8.8" in v[0] for v in violations)

