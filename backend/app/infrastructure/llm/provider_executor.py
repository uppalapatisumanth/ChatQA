"""
Provider Executor with Unified Retry, Timeout, and Failure Classification Policies.

Enforces:
  - Per-attempt timeout passed directly to HTTP client / SDK layer (LLM_CALL_TIMEOUT_SECONDS)
  - Per-call total timeout budget across retries & backoffs (LLM_MAX_TOTAL_SECONDS_PER_CALL)
  - Zero thread-abandonment (real transport/HTTP timeouts only)
  - Deterministic failure classification (ProviderFailureClass)
  - Zero-retry on PROVIDER_QUOTA_EXHAUSTED and PROVIDER_MISCONFIGURED
  - Bounded retries on PROVIDER_INVALID_RESPONSE and PROVIDER_UNAVAILABLE
  - In-flight step safety: failed attempts produce no usable action
  - Secret sanitization on all exception and telemetry pathways
"""
import datetime
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

from backend.app.configuration.credentials import sanitize_text
from backend.app.domain.models.provider_policy import (
    ExecutionMode,
    ProviderCallRecord,
    ProviderFailureClass,
    classify_provider_failure,
    extract_retry_delay_seconds,
    is_daily_quota_429,
)
from backend.app.infrastructure.llm.interface import LLMProvider

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class ProviderExecutionError(Exception):
    """
    Raised when an LLM provider invocation fails according to policy.
    Carries the canonical failure class, sanitized error, and telemetry call record.
    """
    def __init__(
        self,
        message: str,
        failure_class: ProviderFailureClass,
        call_record: Optional[ProviderCallRecord] = None,
        original_error: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.failure_class = failure_class
        self.call_record = call_record
        self.original_error = original_error


@dataclass
class LLMExecutionConfig:
    """Configurable timeouts and retry limits for provider execution."""
    call_timeout_seconds: float = 30.0
    max_total_seconds_per_call: float = 60.0
    max_invalid_response_retries: int = 2
    max_transient_retries: int = 2
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 10.0

    @classmethod
    def from_env(cls) -> "LLMExecutionConfig":
        """Builds configuration from environment variables or defaults."""
        call_timeout = float(os.environ.get("LLM_CALL_TIMEOUT_SECONDS", "30.0"))
        max_total = float(os.environ.get("LLM_MAX_TOTAL_SECONDS_PER_CALL", "60.0"))
        max_total = max(max_total, call_timeout)
        return cls(
            call_timeout_seconds=call_timeout,
            max_total_seconds_per_call=max_total,
        )


class ProviderExecutor:
    """
    Wraps an LLMProvider with resilient execution policies:
    HTTP-layer per-attempt timeout, logical-call total budget, classification,
    and structured retry handling without thread-abandonment.
    """

    def __init__(
        self,
        provider: LLMProvider,
        provider_name: str,
        model: str,
        execution_mode: ExecutionMode = ExecutionMode.GEMINI_CERTIFIED,
        config: Optional[LLMExecutionConfig] = None,
        secrets_to_redact: Optional[List[str]] = None,
        run_ctx: Optional[Any] = None,
        budget_tracker: Optional[Any] = None,
    ):
        self.provider = provider
        self.provider_name = provider_name
        self.model = model
        self.execution_mode = execution_mode
        self.config = config or LLMExecutionConfig.from_env()
        self.secrets_to_redact = secrets_to_redact or []
        self.run_ctx = run_ctx
        self.budget_tracker = budget_tracker
        if self.budget_tracker and hasattr(self.provider, "budget_tracker"):
            self.provider.budget_tracker = self.budget_tracker


    def _sanitize(self, text: str) -> str:
        """Sanitizes text against known and adapter secrets."""
        adapter_key = getattr(self.provider, "api_key", None)
        extra = list(self.secrets_to_redact)
        if adapter_key:
            extra.append(adapter_key)
        return sanitize_text(text, extra_secrets=extra)

    def execute_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        task: str = "GENERAL",
        role: str = "",
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Tuple[T, ProviderCallRecord]:
        """
        Executes a structured LLM call adhering to retry and timeout bounds.
        Returns (validated_model_instance, call_record).
        Raises ProviderExecutionError on policy exhaustion or unrecoverable error.
        """
        return self._execute_loop(
            is_structured=True,
            call_fn=lambda per_attempt_to: self.provider.generate_structured(
                prompt=prompt,
                response_model=response_model,
                system_prompt=system_prompt,
                temperature=temperature,
                task=task,
                max_tokens=max_tokens,
                timeout=per_attempt_to,
                **kwargs,
            ),
            task=task,
            role=role,
            override_timeout=timeout,
        )

    def execute_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        task: str = "GENERAL",
        role: str = "",
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Tuple[str, ProviderCallRecord]:
        """
        Executes a plain-text LLM call adhering to retry and timeout bounds.
        Returns (text_response, call_record).
        Raises ProviderExecutionError on policy exhaustion or unrecoverable error.
        """
        return self._execute_loop(
            is_structured=False,
            call_fn=lambda per_attempt_to: self.provider.generate_text(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                task=task,
                timeout=per_attempt_to,
                **kwargs,
            ),
            task=task,
            role=role,
            override_timeout=timeout,
        )

    def _execute_loop(
        self,
        is_structured: bool,
        call_fn: Callable[[float], Any],
        task: str,
        role: str,
        override_timeout: Optional[float] = None,
    ) -> Tuple[Any, ProviderCallRecord]:
        """
        Core retry and HTTP-timeout loop for provider execution.
        """
        start_time = time.perf_counter()
        total_cap_s = self.config.max_total_seconds_per_call
        per_attempt_cfg_s = override_timeout or self.config.call_timeout_seconds

        p_ident = f"{self.provider_name} {getattr(self.provider, 'name', '')} {self.provider.__class__.__name__}".lower()
        if getattr(self, "run_ctx", None) and self.run_ctx.quota_exhausted and "gemini" in p_ident:
            raise ProviderExecutionError(
                message="429 ResourceExhausted: Daily or project quota exhausted. Zero further requests in this run.",
                failure_class=ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED,
            )

        if getattr(self, "run_ctx", None) and getattr(self.run_ctx, "max_gemini_calls", None) is not None:
            if "gemini" in p_ident and self.run_ctx.gemini_request_count >= self.run_ctx.max_gemini_calls:
                raise ProviderExecutionError(
                    message=f"Gemini call ceiling reached: stopped at {self.run_ctx.gemini_request_count} Gemini calls.",
                    failure_class=ProviderFailureClass.PROVIDER_UNAVAILABLE,
                )

        attempt = 0
        last_failure_class: Optional[ProviderFailureClass] = None
        last_error_sanitized: Optional[str] = None
        timed_out_flag = False
        retry_delay_hint: Optional[float] = None
        quota_metric: Optional[str] = None
        accumulated_wait_ms: float = 0.0

        while True:
            attempt += 1
            now = time.perf_counter()
            elapsed_s = now - start_time
            remaining_total_s = total_cap_s - elapsed_s

            if remaining_total_s <= 0.0:
                timed_out_flag = True
                last_failure_class = ProviderFailureClass.PROVIDER_UNAVAILABLE
                last_error_sanitized = f"Total call budget exhausted ({total_cap_s}s)"
                break

            # Check scenario budget ceiling
            if self.budget_tracker and hasattr(self.budget_tracker, "remaining_scenario_seconds"):
                if self.budget_tracker.remaining_scenario_seconds() <= 0.0:
                    timed_out_flag = True
                    last_failure_class = ProviderFailureClass.PROVIDER_UNAVAILABLE
                    last_error_sanitized = "Scenario deadline ceiling exceeded"
                    break

            # Bound attempt timeout by remaining total logical call budget
            effective_attempt_timeout = min(per_attempt_cfg_s, remaining_total_s)

            attempt_start = time.perf_counter()
            attempt_success = False
            result = None
            caught_exc: Optional[Exception] = None

            p_ident_attempt = f"{self.provider_name} {getattr(self.provider, 'name', '')} {self.provider.__class__.__name__}".lower()
            is_gemini_attempt = "gemini" in p_ident_attempt and "mock" not in p_ident_attempt
            is_replay_mode = os.environ.get("CHATQA_LLM_CACHE", "").strip().lower() == "replay"
            if is_gemini_attempt and getattr(self, "run_ctx", None) is not None:
                max_g = getattr(self.run_ctx, "max_gemini_calls", None)
                if max_g is not None and self.run_ctx.gemini_request_count >= max_g:
                    raise ProviderExecutionError(
                        message=f"Gemini call ceiling reached: stopped at {self.run_ctx.gemini_request_count} Gemini calls.",
                        failure_class=ProviderFailureClass.PROVIDER_UNAVAILABLE,
                    )
                if not is_replay_mode:
                    self.run_ctx.gemini_request_count += 1

            try:
                # Direct HTTP-level call with effective_attempt_timeout passed to transport
                result = call_fn(effective_attempt_timeout)
                attempt_success = True
            except Exception as exc:
                caught_exc = exc

            attempt_elapsed_ms = (time.perf_counter() - attempt_start) * 1000.0

            if attempt_success:
                # Success path
                total_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                raw_prov = getattr(self.provider, "name", None)
                actual_prov = str(raw_prov) if (isinstance(raw_prov, str) and raw_prov) else (str(self.provider_name) if (isinstance(self.provider_name, str) and self.provider_name) else self.provider.__class__.__name__)
                raw_model = getattr(self.provider, "model", None)
                actual_model = str(raw_model) if (isinstance(raw_model, str) and raw_model) else (str(self.model) if (isinstance(self.model, str) and self.model) else "unknown")

                raw_pacing = getattr(self.provider, "_last_pacing_wait_s", 0.0)
                pacing_wait_s = float(raw_pacing) if isinstance(raw_pacing, (int, float)) else 0.0
                call_pacing_ms = pacing_wait_s * 1000.0
                total_wait_ms = accumulated_wait_ms + call_pacing_ms
                api_ms = max(0.0, attempt_elapsed_ms - call_pacing_ms)

                record = ProviderCallRecord(
                    provider=actual_prov,
                    model=actual_model,
                    role=role,
                    task=task,
                    execution_mode=self.execution_mode,
                    attempt_number=attempt,
                    max_attempts=attempt,
                    success=True,
                    failure_class=None,
                    error_sanitized=None,
                    latency_ms=round(attempt_elapsed_ms, 2),
                    wait_ms=round(total_wait_ms, 2),
                    api_ms=round(api_ms, 2),
                    total_elapsed_ms=round(total_elapsed_ms, 2),
                    per_attempt_timeout_s=per_attempt_cfg_s,
                    total_cap_s=total_cap_s,
                    timed_out=False,
                )
                if is_gemini_attempt and getattr(self, 'run_ctx', None) is not None and not is_replay_mode:
                    record._already_counted = True
                return result, record

            # Error handling & classification
            raw_err_msg = str(caught_exc)
            sanitized_msg = self._sanitize(raw_err_msg)
            last_error_sanitized = sanitized_msg

            # Classify error
            f_class = classify_provider_failure(caught_exc)
            last_failure_class = f_class

            # Check for retry-delay hint
            retry_delay_hint = extract_retry_delay_seconds(raw_err_msg)

            # Check for quota metric in error
            if f_class == ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED:
                quota_metric = "PerDay_Quota" if is_daily_quota_429(raw_err_msg) else "ResourceExhausted"

            # 1. PROVIDER_QUOTA_EXHAUSTED -> DO NOT RETRY
            if f_class == ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED:
                logger.warning(f"[PROVIDER POLICY] Daily/project quota exhausted: {sanitized_msg}. Zero retries.")
                if getattr(self, "run_ctx", None):
                    self.run_ctx.mark_quota_exhausted(reason=sanitized_msg)
                break

            # 1b. Per-minute 429 Rate Limit (Free tier 5 req/min) -> Short wait, not a failure, not daily quota
            is_429 = (
                getattr(caught_exc, "status_code", None) == 429
                or getattr(caught_exc, "code", None) == 429
                or "429" in raw_err_msg
                or "resource_exhausted" in raw_err_msg.lower()
            )
            is_transient_rate_limit = is_429 and not is_daily_quota_429(raw_err_msg)
            if is_transient_rate_limit:
                max_rate_limit_retries = max(self.config.max_transient_retries, 4)
                if attempt > max_rate_limit_retries:
                    logger.warning(f"[PROVIDER POLICY] Max rate limit retries ({max_rate_limit_retries}) reached.")
                    break
                wait_s = retry_delay_hint if (retry_delay_hint is not None and retry_delay_hint > 0) else 13.0
                logger.info(
                    f"[PROVIDER POLICY] Per-minute 429 rate limit detected (wait={wait_s:.1f}s). "
                    f"Treating as short wait, not a failure or daily quota."
                )
                print(f"  [RATE LIMIT 429] Free tier 5 req/min ceiling hit: waiting {wait_s:.1f}s before retry...")
                sleep_dur = min(wait_s, 0.005) if os.environ.get("PYTEST_CURRENT_TEST") else wait_s

                # Check scenario budget ceiling
                if self.budget_tracker and hasattr(self.budget_tracker, "remaining_scenario_seconds"):
                    try:
                        rem_scenario = self.budget_tracker.remaining_scenario_seconds()
                        if isinstance(rem_scenario, (int, float)):
                            if rem_scenario <= 0.0:
                                timed_out_flag = True
                                last_failure_class = ProviderFailureClass.PROVIDER_UNAVAILABLE
                                last_error_sanitized = "Scenario budget ceiling exceeded during 429 wait"
                                break
                            if sleep_dur > rem_scenario:
                                sleep_dur = rem_scenario
                    except Exception:
                        pass

                time.sleep(sleep_dur)
                accumulated_wait_ms += wait_s * 1000.0
                total_cap_s += wait_s
                continue

            # 2. PROVIDER_MISCONFIGURED -> DO NOT RETRY
            if f_class == ProviderFailureClass.PROVIDER_MISCONFIGURED:
                logger.warning(f"[PROVIDER POLICY] Provider misconfigured (400/401/403/404): {sanitized_msg}. Zero retries.")
                break

            # 3. Check retry limits based on failure class
            max_retries_for_class = (
                self.config.max_invalid_response_retries
                if f_class == ProviderFailureClass.PROVIDER_INVALID_RESPONSE
                else self.config.max_transient_retries
            )

            if attempt > max_retries_for_class:
                logger.warning(f"[PROVIDER POLICY] Max retries ({max_retries_for_class}) reached for {f_class.value}.")
                break

            # Calculate backoff delay
            backoff_s = self.config.initial_backoff_seconds * (2 ** (attempt - 1))
            if retry_delay_hint is not None:
                backoff_s = max(backoff_s, retry_delay_hint)
            backoff_s = min(backoff_s, self.config.max_backoff_seconds)

            # Check if sleeping backoff fits within total budget
            now = time.perf_counter()
            remaining_after_attempt = total_cap_s - (now - start_time)
            if backoff_s >= remaining_after_attempt:
                logger.warning(f"[PROVIDER POLICY] Retry backoff ({backoff_s:.1f}s) exceeds remaining call budget ({remaining_after_attempt:.1f}s).")
                break

            # Check scenario budget ceiling
            if self.budget_tracker and hasattr(self.budget_tracker, "remaining_scenario_seconds"):
                try:
                    rem_scenario = self.budget_tracker.remaining_scenario_seconds()
                    if isinstance(rem_scenario, (int, float)):
                        if rem_scenario <= 0.0 or backoff_s >= rem_scenario:
                            logger.warning(f"[PROVIDER POLICY] Retry backoff ({backoff_s:.1f}s) exceeds remaining scenario budget ({rem_scenario:.1f}s).")
                            timed_out_flag = True
                            break
                except Exception:
                    pass

            logger.info(f"[PROVIDER POLICY] Retrying ({attempt}) after {backoff_s:.1f}s for {f_class.value}...")
            sleep_duration = min(backoff_s, 0.005) if os.environ.get("PYTEST_CURRENT_TEST") else backoff_s
            time.sleep(sleep_duration)
            accumulated_wait_ms += backoff_s * 1000.0

        # Loop ended without success
        total_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        raw_prov = getattr(self.provider, "name", None)
        actual_prov = str(raw_prov) if (isinstance(raw_prov, str) and raw_prov) else (str(self.provider_name) if (isinstance(self.provider_name, str) and self.provider_name) else self.provider.__class__.__name__)
        raw_model = getattr(self.provider, "model", None)
        actual_model = str(raw_model) if (isinstance(raw_model, str) and raw_model) else (str(self.model) if (isinstance(self.model, str) and self.model) else "unknown")

        raw_pacing = getattr(self.provider, "_last_pacing_wait_s", 0.0)
        pacing_wait_s = float(raw_pacing) if isinstance(raw_pacing, (int, float)) else 0.0
        call_pacing_ms = pacing_wait_s * 1000.0
        total_wait_ms = accumulated_wait_ms + call_pacing_ms
        api_ms = max(0.0, total_elapsed_ms - total_wait_ms)

        final_record = ProviderCallRecord(
            provider=actual_prov,
            model=actual_model,
            role=role,
            task=task,
            execution_mode=self.execution_mode,
            attempt_number=attempt,
            max_attempts=attempt,
            success=False,
            failure_class=last_failure_class,
            error_sanitized=last_error_sanitized,
            latency_ms=round(total_elapsed_ms, 2),
            wait_ms=round(total_wait_ms, 2),
            api_ms=round(api_ms, 2),
            total_elapsed_ms=round(total_elapsed_ms, 2),
            per_attempt_timeout_s=per_attempt_cfg_s,
            total_cap_s=total_cap_s,
            timed_out=timed_out_flag,
            quota_metric=quota_metric,
            retry_delay_hint_s=retry_delay_hint,
        )

        raise ProviderExecutionError(
            message=f"Provider call failed [{last_failure_class.value if last_failure_class else 'UNKNOWN'}]: {last_error_sanitized}",
            failure_class=last_failure_class or ProviderFailureClass.PROVIDER_UNAVAILABLE,
            call_record=final_record,
            original_error=caught_exc,
        )

