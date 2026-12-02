"""
Pre-Run Provider Health Gate — ChatQA Phase 9B.

Executes a minimal, contract-valid structured inference check before scenario execution
and before launching any browser session.

Enforces:
  - Exactly ONE structured generation request (CompactAgentAction contract)
  - Zero toy payloads (uses full production Pydantic contract)
  - Deterministic failure classification on failure
  - Zero raw secret exposure
  - Fast-fail before browser startup
"""
import logging
import os
import time
from typing import Any, Dict, List, Optional

from backend.app.configuration.credentials import sanitize_text
from backend.app.domain.models.provider_policy import (
    HealthGateResult,
    ProviderFailureClass,
    classify_provider_failure,
    extract_retry_delay_seconds,
    is_daily_quota_429,
)
from backend.app.infrastructure.llm.interface import LLMProvider

logger = logging.getLogger(__name__)


class ProviderHealthGate:
    """
    Validates that a provider is reachable, authorized, and able to return
    a valid structured CompactAgentAction decision before starting a test run.
    """

    HEALTH_GATE_PROMPT = (
        "Respond with a valid initial standby action to verify model connectivity and structured output schema adherence."
    )
    HEALTH_GATE_SYSTEM = (
        "You are an automated QA agent health-check validator. Output a valid CompactAgentAction JSON."
    )

    def __init__(
        self,
        provider: LLMProvider,
        provider_name: str,
        model: str,
        timeout_seconds: float = 30.0,
        secrets_to_redact: Optional[List[str]] = None,
        quota_ledger: Optional[Any] = None,
    ):
        self.provider = provider
        raw_p = provider_name if isinstance(provider_name, str) else (getattr(provider, "name", None) if isinstance(getattr(provider, "name", None), str) else provider.__class__.__name__)
        self.provider_name = str(raw_p) if (isinstance(raw_p, str) and raw_p) else "unknown"
        raw_m = model if isinstance(model, str) else (getattr(provider, "model", None) if isinstance(getattr(provider, "model", None), str) else "unknown")
        self.model = str(raw_m) if (isinstance(raw_m, str) and raw_m) else "unknown"
        self.timeout_seconds = timeout_seconds
        self.secrets_to_redact = secrets_to_redact or []
        self.quota_ledger = quota_ledger

    def _sanitize(self, text: str) -> str:
        adapter_key = getattr(self.provider, "api_key", None)
        extra = list(self.secrets_to_redact)
        if adapter_key:
            extra.append(adapter_key)
        return sanitize_text(text, extra_secrets=extra)

    def run_gate(self) -> HealthGateResult:
        """
        Runs the pre-run health gate using the real CompactAgentAction schema.
        Consumes at most ONE generate_structured call.
        Returns a HealthGateResult.
        """
        t0 = time.perf_counter()

        # Step 1: Basic adapter self-check (if available)
        try:
            if not self.provider.health_check():
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return HealthGateResult(
                    passed=False,
                    provider=self.provider_name,
                    model=self.model,
                    latency_ms=round(latency_ms, 2),
                    failure_class=ProviderFailureClass.PROVIDER_MISCONFIGURED,
                    error_sanitized="Adapter health_check returned False (unconfigured or invalid credentials)",
                    structured_contract_verified=False,
                )
        except Exception as hc_exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            sanitized = self._sanitize(str(hc_exc))
            f_class = classify_provider_failure(hc_exc)
            return HealthGateResult(
                passed=False,
                provider=self.provider_name,
                model=self.model,
                latency_ms=round(latency_ms, 2),
                failure_class=f_class,
                error_sanitized=f"health_check exception: {sanitized}",
                structured_contract_verified=False,
            )

        # Step 2: Exactly ONE structured generation call (zero retries) using real CompactAgentAction
        from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction
        from backend.app.application.harness.quota_ledger import global_quota_ledger

        ledger = self.quota_ledger if self.quota_ledger is not None else global_quota_ledger

        # If provider is Gemini, check quota ledger first
        if self.provider_name == "gemini":
            try:
                ledger.assert_quota_available(self.model, needed=1)
            except Exception as q_err:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return HealthGateResult(
                    passed=False,
                    provider=self.provider_name,
                    model=self.model,
                    latency_ms=round(latency_ms, 2),
                    failure_class=ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED,
                    error_sanitized=str(q_err),
                    structured_contract_verified=False,
                )

        try:
            if self.provider_name == "gemini" and getattr(self.provider, "_records_quota_attempts", False) is not True:
                ledger.record_request(self.model, count=1)

            result = self.provider.generate_structured(
                prompt=self.HEALTH_GATE_PROMPT,
                response_model=CompactAgentAction,
                system_prompt=self.HEALTH_GATE_SYSTEM,
                temperature=0.0,
                task="HEALTH_GATE",
                timeout=self.timeout_seconds,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(result, tuple) and len(result) >= 1:
                result = result[0]

            if not isinstance(result, CompactAgentAction):
                return HealthGateResult(
                    passed=False,
                    provider=self.provider_name,
                    model=self.model,
                    latency_ms=round(latency_ms, 2),
                    failure_class=ProviderFailureClass.PROVIDER_INVALID_RESPONSE,
                    error_sanitized=f"Response was not a CompactAgentAction instance (got {type(result)})",
                    structured_contract_verified=False,
                )

            return HealthGateResult(
                passed=True,
                provider=self.provider_name,
                model=self.model,
                latency_ms=round(latency_ms, 2),
                failure_class=None,
                error_sanitized=None,
                structured_contract_verified=True,
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            sanitized = self._sanitize(str(exc))
            f_class = classify_provider_failure(exc)
            return HealthGateResult(
                passed=False,
                provider=self.provider_name,
                model=self.model,
                latency_ms=round(latency_ms, 2),
                failure_class=f_class,
                error_sanitized=sanitized,
                structured_contract_verified=False,
            )

