import datetime
import json
import logging
import re
import time
from typing import Any, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

from backend.app.domain.models.telemetry import LLMCallTelemetry
from backend.app.infrastructure.llm.interface import LLMProvider

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class OpenAICompatAdapter(LLMProvider):
    """
    OpenAI-Compatible Chat Completions Adapter.
    Supports Groq (https://api.groq.com/openai/v1), OpenRouter (https://openrouter.ai/api/v1),
    OpenAI (https://api.openai.com/v1), vLLM, LM Studio, or any /chat/completions endpoint.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 45.0,
        provider_label: str = "OpenAICompatAdapter",
    ):
        super().__init__()
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.provider_label = provider_label
        self.request_count: int = 0

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=3.0, read=5.0, write=5.0, pool=2.0)) as client:
                res = client.get(f"{self.base_url}/models", headers=self._headers())
                return res.status_code == 200
        except Exception as e:
            logger.warning(f"{self.provider_label} health check failed: {e}")
            return False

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
        client_timeout = httpx.Timeout(
            connect=min(8.0, effective_timeout),
            read=effective_timeout,
            write=effective_timeout,
            pool=5.0,
        )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            self.request_count += 1
            with httpx.Client(timeout=client_timeout) as client:
                res = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                res.raise_for_status()
                data = res.json()

            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            usage = data.get("usage") or {}
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=req_end,
                    latency_ms=round(latency_ms, 2),
                    provider=self.provider_label,
                    model=self.model,
                    task=task,
                    success=True,
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    requested_max_tokens=max_tokens,
                    timeout_s=effective_timeout,
                    estimated_cost_usd=0.0,
                )
            )
            return str(content).strip()
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=req_end,
                    latency_ms=round(latency_ms, 2),
                    provider=self.provider_label,
                    model=self.model,
                    task=task,
                    success=False,
                    error=str(e),
                    requested_max_tokens=max_tokens,
                    timeout_s=effective_timeout,
                    estimated_cost_usd=0.0,
                )
            )
            raise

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
        client_timeout = httpx.Timeout(
            connect=min(8.0, effective_timeout),
            read=effective_timeout,
            write=effective_timeout,
            pool=5.0,
        )

        schema = response_model.model_json_schema()
        compact_schema = json.dumps(schema, separators=(",", ":"))
        augmented_system = (
            (system_prompt + "\n\n" if system_prompt else "")
            + f"Respond ONLY with a valid JSON object strictly matching this JSON Schema:\n{compact_schema}"
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": augmented_system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens or 1024,
            "response_format": {"type": "json_object"},
        }

        try:
            self.request_count += 1
            with httpx.Client(timeout=client_timeout) as client:
                res = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                res.raise_for_status()
                data = res.json()

            raw_text = str((data.get("choices") or [{}])[0].get("message", {}).get("content", "{}")).strip()
            # Strip markdown json fences if present
            if raw_text.startswith("```"):
                raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
                raw_text = re.sub(r"\s*```$", "", raw_text)

            usage = data.get("usage") or {}
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

            parsed = response_model.model_validate_json(raw_text)
            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=req_end,
                    latency_ms=round(latency_ms, 2),
                    provider=self.provider_label,
                    model=self.model,
                    task=task,
                    success=True,
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    requested_max_tokens=max_tokens or 1024,
                    timeout_s=effective_timeout,
                    estimated_cost_usd=0.0,
                )
            )
            return parsed
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=req_end,
                    latency_ms=round(latency_ms, 2),
                    provider=self.provider_label,
                    model=self.model,
                    task=task,
                    success=False,
                    error=str(e),
                    requested_max_tokens=max_tokens or 1024,
                    timeout_s=effective_timeout,
                    estimated_cost_usd=0.0,
                )
            )
            raise
