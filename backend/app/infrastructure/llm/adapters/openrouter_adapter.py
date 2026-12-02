"""
OpenRouter Provider Adapter for ChatQA Pro.

Connects to OpenRouter's OpenAI-compatible API endpoint (https://openrouter.ai/api/v1).
Supports fast cloud models (e.g. google/gemini-2.0-flash-001, anthropic/claude-3.5-haiku,
meta-llama/llama-3.3-70b-instruct).
Never exposes API keys in telemetry, logs, or error traces.
"""
import datetime
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Type, TypeVar
import httpx
from pydantic import BaseModel

from backend.app.configuration.credentials import get_credential, sanitize_text
from backend.app.domain.models.telemetry import LLMCallTelemetry
from backend.app.infrastructure.llm.interface import LLMProvider

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class OpenRouterAdapter(LLMProvider):
    """
    OpenRouter Cloud AI Adapter.
    Uses OpenRouter's chat completions API with strict telemetry, token accounting,
    and automatic credential sanitization.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "google/gemini-2.0-flash-001",
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_seconds: float = 30.0,
    ):
        super().__init__()
        self.api_key = api_key or get_credential("OPENROUTER_API_KEY")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def health_check(self) -> bool:
        """
        Lightweight health check against OpenRouter.
        Returns False immediately if no API key is configured.
        """
        if not self.api_key:
            return False

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/chatqa-pro",
            "X-Title": "ChatQA Pro Autonomous QA",
        }

        try:
            with httpx.Client(timeout=8.0) as client:
                res = client.get(f"{self.base_url}/models", headers=headers)
                return res.status_code == 200
        except Exception as e:
            logger.warning(f"OpenRouter health check failed: {sanitize_text(str(e), [self.api_key])}")
            return False

    def _estimate_cost_usd(self, input_tokens: Optional[int], output_tokens: Optional[int]) -> float:
        # Generic rate estimate: ~$0.15 / 1M prompt, $0.60 / 1M completion
        inp = (input_tokens or 0) * (0.15 / 1_000_000.0)
        out = (output_tokens or 0) * (0.60 / 1_000_000.0)
        return round(inp + out, 6)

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
        t0 = time.perf_counter()
        req_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        effective_timeout = timeout if timeout is not None else self.timeout_seconds

        if not self.api_key:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OpenRouterAdapter",
                model=self.model,
                task=task,
                success=False,
                error="OpenRouter API key is not configured.",
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise ValueError("OpenRouter API key is not configured.")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/chatqa-pro",
            "X-Title": "ChatQA Pro Autonomous QA",
            "Content-Type": "application/json",
        }

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=effective_timeout) as client:
                res = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                res.raise_for_status()
                data = res.json()

            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens")
            output_tokens = usage.get("completion_tokens")

            choices = data.get("choices", [])
            raw_text = choices[0].get("message", {}).get("content", "").strip() if choices else ""

            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OpenRouterAdapter",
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
            return raw_text

        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            sanitized_err = sanitize_text(str(e), [self.api_key])
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OpenRouterAdapter",
                model=self.model,
                task=task,
                success=False,
                error=sanitized_err,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise RuntimeError(f"OpenRouter generation failed: {sanitized_err}") from e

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

        if not self.api_key:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OpenRouterAdapter",
                model=self.model,
                task=task,
                success=False,
                error="OpenRouter API key is not configured.",
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise ValueError("OpenRouter API key is not configured.")

        schema = response_model.model_json_schema()
        compact_schema = json.dumps(schema, separators=(",", ":"))
        augmented_system = (
            (system_prompt + "\n\n" if system_prompt else "")
            + f"Respond ONLY with a valid JSON object strictly matching this schema:\n{compact_schema}"
        )

        messages = [
            {"role": "system", "content": augmented_system},
            {"role": "user", "content": prompt},
        ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/chatqa-pro",
            "X-Title": "ChatQA Pro Autonomous QA",
            "Content-Type": "application/json",
        }

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        try:
            with httpx.Client(timeout=effective_timeout) as client:
                res = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                res.raise_for_status()
                data = res.json()

            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens")
            output_tokens = usage.get("completion_tokens")

            choices = data.get("choices", [])
            raw_text = choices[0].get("message", {}).get("content", "{}").strip() if choices else "{}"

            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OpenRouterAdapter",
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

            # Robust cleanup
            clean_text = raw_text
            if "<think>" in clean_text:
                clean_text = re.sub(r"<think>.*?</think>", "", clean_text, flags=re.DOTALL).strip()

            if clean_text.startswith("```"):
                clean_text = re.sub(r"^```(?:json)?\s*", "", clean_text)
                clean_text = re.sub(r"\s*```$", "", clean_text)
                clean_text = clean_text.strip()

            try:
                return response_model.model_validate_json(clean_text)
            except Exception as e:
                logger.warning(f"OpenRouter raw JSON validation failed, attempting substring extraction: {e}")
                first_brace = clean_text.find("{")
                last_brace = clean_text.rfind("}")
                if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                    extracted_json = clean_text[first_brace : last_brace + 1]
                    return response_model.model_validate_json(extracted_json)
                first_brace_raw = raw_text.find("{")
                last_brace_raw = raw_text.rfind("}")
                if first_brace_raw != -1 and last_brace_raw != -1 and last_brace_raw > first_brace_raw:
                    return response_model.model_validate_json(raw_text[first_brace_raw : last_brace_raw + 1])
                raise

        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            sanitized_err = sanitize_text(str(e), [self.api_key])
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OpenRouterAdapter",
                model=self.model,
                task=task,
                success=False,
                error=sanitized_err,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise RuntimeError(f"OpenRouter structured generation failed: {sanitized_err}") from e
