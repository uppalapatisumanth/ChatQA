import datetime
import json
import logging
import os
import time
from typing import Any, Optional, Type, TypeVar
from pydantic import BaseModel

from backend.app.configuration.credentials import get_credential, sanitize_text
from backend.app.domain.models.telemetry import LLMCallTelemetry
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.llm_cache import (
    get_llm_cache_mode,
    load_cached_structured,
    load_cached_text,
    save_cached_structured,
    save_cached_text,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


_GLOBAL_LAST_GEMINI_CALL_TS: float = 0.0


class GeminiAdapter(LLMProvider):
    """
    Google Gemini Provider Adapter.
    Uses the google-genai SDK (google.genai.Client) with HTTP-layer timeouts and request accounting.
    Task telemetry and token/cost accounting are preserved.
    Never exposes API keys in telemetry, logs, or error traces.
    """

    _records_quota_attempts: bool = True

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.2,
        timeout_seconds: float = 30.0,
        pacing_seconds: Optional[float] = None,
    ):
        super().__init__()
        self.api_key = api_key or get_credential("GEMINI_API_KEY", ["GOOGLE_API_KEY"])
        self.model = model
        self.default_temperature = temperature
        self.timeout_seconds = timeout_seconds
        if pacing_seconds is not None:
            self.pacing_seconds = pacing_seconds
        elif "GEMINI_PACING_SECONDS" in os.environ:
            self.pacing_seconds = float(os.environ["GEMINI_PACING_SECONDS"])
        else:
            try:
                from backend.app.application.harness.quota_ledger import global_quota_ledger
                self.pacing_seconds = global_quota_ledger.get_pacing_seconds(self.model)
            except Exception:
                self.pacing_seconds = 13.0
        self._last_call_timestamp: float = 0.0
        self._last_pacing_wait_s: float = 0.0
        self.budget_tracker: Optional[Any] = None
        self._genai_client = None
        self.request_count: int = 0
        self._startup_health_ok: Optional[bool] = None

        if self.api_key:
            try:
                from google import genai  # type: ignore[import]

                self._genai_client = genai.Client(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini client: {sanitize_text(str(e), [self.api_key])}")
                self._genai_client = None

    def _wait_for_pacing(self) -> float:
        """Enforces minimum inter-call delay (e.g. >= 13 seconds) to avoid hitting 5 req/min rate limits."""
        global _GLOBAL_LAST_GEMINI_CALL_TS
        self._last_pacing_wait_s = 0.0
        if self.pacing_seconds <= 0.0:
            return 0.0
        # If running in pytest test suite without live pacing flag, skip sleep
        if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("TEST_LIVE_PACING"):
            return 0.0
        now = time.time()
        elapsed = now - _GLOBAL_LAST_GEMINI_CALL_TS
        wait_duration = 0.0
        if elapsed < self.pacing_seconds:
            sleep_time = self.pacing_seconds - elapsed
            if getattr(self, "budget_tracker", None) and hasattr(self.budget_tracker, "remaining_scenario_seconds"):
                try:
                    rem_scenario = self.budget_tracker.remaining_scenario_seconds()
                    if isinstance(rem_scenario, (int, float)):
                        if rem_scenario <= 0.0:
                            raise TimeoutError(f"Scenario budget ceiling exceeded during Gemini pacing wait ({self.pacing_seconds}s)")
                        if sleep_time > rem_scenario:
                            sleep_time = rem_scenario
                except TimeoutError:
                    raise
                except Exception:
                    pass
            logger.info(f"[GEMINI PACING] Spacing Gemini calls: waiting {sleep_time:.2f}s (minimum spacing {self.pacing_seconds}s)")
            print(f"  [GEMINI PACING] Spacing Gemini calls: waiting {sleep_time:.1f}s to respect 5 req/min rate limit...")
            time.sleep(sleep_time)
            wait_duration = sleep_time
        _GLOBAL_LAST_GEMINI_CALL_TS = time.time()
        self._last_call_timestamp = _GLOBAL_LAST_GEMINI_CALL_TS
        self._last_pacing_wait_s = wait_duration
        return wait_duration


    def _record_ledger_attempt(self) -> None:
        """Record every outbound generate_content attempt (including failures/retries) in quota ledger."""
        try:
            from backend.app.application.harness.quota_ledger import global_quota_ledger
            global_quota_ledger.record_request(self.model, count=1)
        except Exception:
            pass

    def health_check(self) -> bool:
        if get_llm_cache_mode() == "replay":
            return True
        if not self.api_key or not self._genai_client:
            return False
        try:
            # Startup-only models.list() check; exempt from generation pacing
            models_iter = self._genai_client.models.list()
            model_names = [m.name for m in models_iter]
            target = self.model.split("/")[-1]
            return any(target in name for name in model_names) or len(model_names) > 0
        except Exception as e:
            logger.warning(f"Gemini health check failed: {sanitize_text(str(e), [self.api_key])}")
            return False

    def _estimate_cost_usd(self, input_tokens: Optional[int], output_tokens: Optional[int]) -> float:
        inp = (input_tokens or 0) * (0.15 / 1_000_000.0)
        out = (output_tokens or 0) * (0.60 / 1_000_000.0)
        return round(inp + out, 6)

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 512,
        task: str = "GENERAL",
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> str:
        t0 = time.perf_counter()
        req_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        effective_timeout = timeout if timeout is not None else self.timeout_seconds
        timeout_ms = int(effective_timeout * 1000)

        if get_llm_cache_mode() == "replay":
            cached = load_cached_text(
                model=self.model,
                prompt=prompt,
                system_prompt=system_prompt,
            )
            if cached is None:
                raise RuntimeError(
                    f"LLM cache miss in CHATQA_LLM_CACHE=replay mode (generate_text, model={self.model})."
                )
            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    latency_ms=0.0,
                    provider="GeminiAdapter",
                    model=self.model,
                    task=task,
                    success=True,
                    requested_max_tokens=max_tokens,
                    timeout_s=effective_timeout,
                    estimated_cost_usd=0.0,
                )
            )
            return cached

        if not self.api_key or not self._genai_client:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="GeminiAdapter",
                model=self.model,
                task=task,
                success=False,
                error="Gemini API key is not configured.",
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise ValueError("Gemini API key is not configured.")

        try:
            from google.genai import types  # type: ignore[import]

            full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

            http_opts = types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            gen_config = types.GenerateContentConfig(
                temperature=temperature if temperature is not None else self.default_temperature,
                max_output_tokens=max_tokens,
                http_options=http_opts,
            )

            self._wait_for_pacing()
            self.request_count += 1
            self._record_ledger_attempt()
            response = self._genai_client.models.generate_content(
                model=self.model,
                contents=full_prompt,
                config=gen_config,
            )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

            usage = getattr(response, "usage_metadata", None)
            input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
            output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="GeminiAdapter",
                model=self.model,
                task=task,
                success=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=self._estimate_cost_usd(input_tokens, output_tokens),
            )
            self.record_telemetry(telemetry)
            out_text = (response.text or "").strip()
            if get_llm_cache_mode() == "record":
                save_cached_text(
                    model=self.model,
                    prompt=prompt,
                    result=out_text,
                    system_prompt=system_prompt,
                )
            return out_text
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            sanitized_err = sanitize_text(str(e), [self.api_key])
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="GeminiAdapter",
                model=self.model,
                task=task,
                success=False,
                error=sanitized_err,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise RuntimeError(f"Gemini generation failed: {sanitized_err}") from e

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
        t0 = time.perf_counter()
        req_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        effective_timeout = timeout if timeout is not None else self.timeout_seconds
        timeout_ms = int(effective_timeout * 1000)

        if get_llm_cache_mode() == "replay":
            cached_obj = load_cached_structured(
                model=self.model,
                prompt=prompt,
                response_model=response_model,
                system_prompt=system_prompt,
            )
            if cached_obj is None:
                raise RuntimeError(
                    f"LLM cache miss in CHATQA_LLM_CACHE=replay mode (generate_structured, model={self.model})."
                )
            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    latency_ms=0.0,
                    provider="GeminiAdapter",
                    model=self.model,
                    task=task,
                    success=True,
                    requested_max_tokens=max_tokens,
                    timeout_s=effective_timeout,
                    estimated_cost_usd=0.0,
                )
            )
            return cached_obj

        if not self.api_key or not self._genai_client:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="GeminiAdapter",
                model=self.model,
                task=task,
                success=False,
                error="Gemini API key is not configured.",
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise ValueError("Gemini API key is not configured.")

        try:
            from google.genai import types  # type: ignore[import]

            schema = response_model.model_json_schema()
            augmented_system = (
                (system_prompt + "\n\n" if system_prompt else "")
                + f"Respond ONLY with a valid JSON object strictly matching this schema:\n{json.dumps(schema)}"
            )

            full_prompt = f"{augmented_system}\n\nUser Prompt: {prompt}"

            http_opts = types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            effective_max_tokens = max(max_tokens, 1024) if max_tokens is not None else 1024
            gen_kwargs: dict = {
                "temperature": temperature,
                "response_mime_type": "application/json",
                "http_options": http_opts,
                "max_output_tokens": effective_max_tokens,
            }
            model_lower = (self.model or "").lower()
            if "2.5" in model_lower and "lite" not in model_lower:
                gen_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            elif "3." in model_lower and "lite" not in model_lower:
                try:
                    gen_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")
                except Exception:
                    pass

            gen_config = types.GenerateContentConfig(**gen_kwargs)

            self._wait_for_pacing()
            self.request_count += 1
            self._record_ledger_attempt()
            response = self._genai_client.models.generate_content(
                model=self.model,
                contents=full_prompt,
                config=gen_config,
            )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

            usage = getattr(response, "usage_metadata", None)
            input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
            output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="GeminiAdapter",
                model=self.model,
                task=task,
                success=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=self._estimate_cost_usd(input_tokens, output_tokens),
            )
            self.record_telemetry(telemetry)

            raw_text = (response.text or "{}").strip()
            try:
                parsed_obj = response_model.model_validate_json(raw_text)
            except Exception:
                first_brace = raw_text.find("{")
                last_brace = raw_text.rfind("}")
                if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                    parsed_obj = response_model.model_validate_json(raw_text[first_brace : last_brace + 1])
                else:
                    raise
            if get_llm_cache_mode() == "record":
                save_cached_structured(
                    model=self.model,
                    prompt=prompt,
                    response_model=response_model,
                    result=parsed_obj,
                    system_prompt=system_prompt,
                )
            return parsed_obj
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            sanitized_err = sanitize_text(str(e), [self.api_key])
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="GeminiAdapter",
                model=self.model,
                task=task,
                success=False,
                error=sanitized_err,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise RuntimeError(f"Gemini structured generation failed: {sanitized_err}") from e
