"""
Run Execution Context & Provider Lifecycle Manager — ChatQA Phase 9B.

Manages run-level execution mode (GEMINI_CERTIFIED vs LOCAL_FALLBACK),
enforces quota run-level guards, validates per-step provenance,
tracks Gemini vs Ollama request counts, and compiles the final RunProviderProvenance.

SECURITY CONTRACT:
- Emits prominent warnings on fallback without exposing raw API keys or secrets.
"""
import logging
import statistics
from typing import Any, Dict, List, Optional

from backend.app.configuration.credentials import sanitize_text
from backend.app.domain.models.provider_policy import (
    ExecutionMode,
    HealthGateResult,
    ProviderCallRecord,
    ProviderFailureClass,
    RunProviderProvenance,
)

logger = logging.getLogger(__name__)


class ProvenanceMismatchError(Exception):
    """Raised when runtime provider/model deviates from expected execution mode contract."""
    pass


class RunExecutionContext:
    """
    Mutable run-level context tracking execution mode, provider transitions,
    and aggregate performance metrics.
    """

    def __init__(
        self,
        configured_provider: str = "gemini",
        configured_model: str = "gemini-2.5-flash",
        allow_local_fallback: bool = False,
        secrets_to_redact: Optional[List[str]] = None,
        max_gemini_calls: Optional[int] = None,
    ):
        self.configured_provider = configured_provider
        self.configured_model = configured_model
        self.allow_local_fallback = allow_local_fallback
        self.secrets_to_redact = secrets_to_redact or []
        self.max_gemini_calls = max_gemini_calls

        self.execution_mode: ExecutionMode = ExecutionMode.GEMINI_CERTIFIED
        self.quota_exhausted: bool = False
        self.fallback_occurred: bool = False
        self.fallback_reason: Optional[str] = None
        self.fallback_at_step: Optional[int] = None
        self.health_gate_result: Optional[HealthGateResult] = None

        self.gemini_request_count: int = 0
        self.ollama_request_count: int = 0
        self.quota_exhaustion_events: int = 0
        self.call_records: List[ProviderCallRecord] = []

    def _sanitize(self, text: str) -> str:
        return sanitize_text(text, extra_secrets=self.secrets_to_redact)

    def set_health_gate_result(self, result: HealthGateResult) -> None:
        """Records the pre-run health gate outcome."""
        self.health_gate_result = result
        if result.passed:
            if "gemini" in result.provider.lower():
                self.gemini_request_count += 1
            elif "ollama" in result.provider.lower():
                self.ollama_request_count += 1

    def switch_to_fallback(self, reason: str, step: Optional[int] = None) -> None:
        """
        Transitions the run to LOCAL_FALLBACK mode.
        Idempotent: once in LOCAL_FALLBACK, never switches back to GEMINI_CERTIFIED.
        Raises RuntimeError if local fallback is not authorized.
        """
        if not self.allow_local_fallback:
            raise RuntimeError(
                f"Cannot switch to LOCAL_FALLBACK: --allow-local-fallback is not enabled. Reason: {self._sanitize(reason)}"
            )

        if self.execution_mode == ExecutionMode.LOCAL_FALLBACK:
            # Already in fallback mode — do not overwrite original trigger reason
            return

        sanitized_reason = self._sanitize(reason)
        self.execution_mode = ExecutionMode.LOCAL_FALLBACK
        self.fallback_occurred = True
        self.fallback_reason = sanitized_reason
        self.fallback_at_step = step

        # Prominent startup/runtime warning without secrets
        logger.warning(
            f"\n"
            f"================================================================================\n"
            f"[RUN POLICY WARNING] Execution switched to LOCAL_FALLBACK\n"
            f"Reason: {sanitized_reason}\n"
            f"Step: {step if step is not None else 'PRE-RUN'}\n"
            f"Subsequent steps will use Ollama. Run result is NOT CERTIFIED.\n"
            f"================================================================================"
        )

    def mark_quota_exhausted(self, reason: str, step: Optional[int] = None) -> None:
        """
        Marks Gemini quota as exhausted for the remainder of this run.
        Triggers fallback if authorized; raises otherwise.
        """
        self.quota_exhausted = True
        self.quota_exhaustion_events += 1
        sanitized_reason = self._sanitize(reason)

        if self.allow_local_fallback:
            self.switch_to_fallback(
                reason=f"{ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED.value}: {sanitized_reason}",
                step=step,
            )
        else:
            logger.error(
                f"[RUN POLICY] Gemini daily/project quota exhausted: {sanitized_reason}. Fallback disabled."
            )

    def record_call(self, record: ProviderCallRecord) -> None:
        """Records a single provider invocation and updates request counters."""
        prov_lower = record.provider.lower()
        if "gemini" in prov_lower:
            if not getattr(record, "_already_counted", False):
                self.gemini_request_count += 1
        elif "ollama" in prov_lower:
            self.ollama_request_count += 1

        self.call_records.append(record)

    def validate_provenance(
        self,
        actual_provider: str,
        actual_model: str,
        step: Optional[int] = None,
    ) -> None:
        """
        Validates that the provider and model used match the expected execution mode.
        Raises ProvenanceMismatchError on violation.
        """
        act_prov_lower = actual_provider.lower()

        if self.execution_mode == ExecutionMode.GEMINI_CERTIFIED:
            # In GEMINI_CERTIFIED mode: provider must be gemini, model must match configured_model
            if "gemini" in self.configured_provider.lower():
                if "gemini" not in act_prov_lower:
                    raise ProvenanceMismatchError(
                        f"PROVIDER_PROVENANCE_MISMATCH: Expected gemini in GEMINI_CERTIFIED mode, got '{actual_provider}'"
                    )
                if actual_model != self.configured_model:
                    raise ProvenanceMismatchError(
                        f"PROVIDER_PROVENANCE_MISMATCH: Expected model '{self.configured_model}', got '{actual_model}'"
                    )
        elif self.execution_mode == ExecutionMode.LOCAL_FALLBACK:
            # In LOCAL_FALLBACK mode: steps after fallback must use ollama/local, never gemini
            if step is not None and self.fallback_at_step is not None:
                if step >= self.fallback_at_step and "gemini" in act_prov_lower:
                    raise ProvenanceMismatchError(
                        f"PROVIDER_PROVENANCE_MISMATCH: Gemini used at step {step} after fallback to LOCAL_FALLBACK at step {self.fallback_at_step}"
                    )

    def build_run_provenance(self) -> RunProviderProvenance:
        """
        Compiles the complete run-level provenance summary.
        """
        latencies = [rec.latency_ms for rec in self.call_records if rec.latency_ms > 0]
        total_llm_ms = sum(latencies)
        avg_llm_ms = round(statistics.mean(latencies), 2) if latencies else 0.0
        max_llm_ms = round(max(latencies), 2) if latencies else 0.0

        total_retries = sum(max(0, rec.attempt_number - 1) for rec in self.call_records)
        total_calls = len(self.call_records)

        is_mock_configured = "mock" in (self.configured_provider or "").lower()
        has_mock_call = any("mock" in (rec.provider or "").lower() for rec in self.call_records)
        all_calls_gemini = (
            len(self.call_records) > 0
            and all(
                "gemini" in (rec.provider or "").lower()
                and "mock" not in (rec.provider or "").lower()
                for rec in self.call_records
            )
        )
        is_verified = (
            (self.execution_mode == ExecutionMode.GEMINI_CERTIFIED)
            and (not self.fallback_occurred)
            and ("gemini" in (self.configured_provider or "").lower())
            and (not is_mock_configured)
            and (not has_mock_call)
            and all_calls_gemini
        )
        if is_mock_configured or has_mock_call:
            cert_note = "provider: MOCK (not a real model), provider_verified: no"
        else:
            cert_note = "CERTIFIED" if is_verified else "LOCAL_FALLBACK (NOT CERTIFIED)"

        hg_passed = self.health_gate_result.passed if self.health_gate_result else None
        hg_latency = self.health_gate_result.latency_ms if self.health_gate_result else None
        hg_fail_class = self.health_gate_result.failure_class if self.health_gate_result else None

        return RunProviderProvenance(
            configured_provider=self.configured_provider,
            configured_model=self.configured_model,
            execution_mode=self.execution_mode,
            fallback_enabled=self.allow_local_fallback,
            fallback_occurred=self.fallback_occurred,
            fallback_reason=self.fallback_reason,
            fallback_at_step=self.fallback_at_step,
            health_gate_passed=hg_passed,
            health_gate_latency_ms=hg_latency,
            health_gate_failure_class=hg_fail_class,
            total_provider_latency_ms=round(total_llm_ms, 2),
            total_llm_latency_ms=round(total_llm_ms, 2),
            average_llm_latency_ms=avg_llm_ms,
            max_llm_latency_ms=max_llm_ms,
            gemini_request_count=self.gemini_request_count,
            ollama_request_count=self.ollama_request_count,
            total_provider_calls=total_calls,
            total_retries=total_retries,
            total_fallbacks=1 if self.fallback_occurred else 0,
            quota_exhaustion_events=self.quota_exhaustion_events,
            per_step_latency_ms=latencies,
            call_records=self.call_records,
            provider_verified=is_verified,
            certification_note=cert_note,
        )

    def get_mixed_engine_label(self, total_steps: int = 0) -> str:
        """Returns a clear tester-facing engine label when a run mixes Gemini and Local."""
        if self.fallback_occurred and self.fallback_at_step is not None and self.fallback_at_step > 1:
            end_label = str(total_steps) if total_steps >= self.fallback_at_step else "N"
            return f"Steps 1-{self.fallback_at_step - 1} Gemini · Steps {self.fallback_at_step}-{end_label} Local (not certified)"
        if self.fallback_occurred or self.execution_mode == ExecutionMode.LOCAL_FALLBACK:
            return f"Local ({self.configured_model}) (not certified)"
        return f"Gemini ({self.configured_model})"

