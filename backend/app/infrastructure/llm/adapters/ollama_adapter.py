import datetime
import json
import logging
import time
from typing import Any, Optional, Type, TypeVar
import httpx
from pydantic import BaseModel
from backend.app.domain.models.telemetry import LLMCallTelemetry
from backend.app.infrastructure.llm.interface import LLMProvider

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class OllamaAdapter(LLMProvider):
    """
    Ollama Provider Adapter for local model execution (zero cost, 100% private).
    Connects to Ollama HTTP API (default http://localhost:11434).
    Uses explicit connect and read timeouts and counts requests at the actual HTTP boundary.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5-coder:7b",
        timeout_seconds: float = 240.0,
    ):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.request_count: int = 0

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=2.0, read=5.0, write=5.0, pool=2.0)) as client:
                res = client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama health check failed: {e}")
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
            connect=min(5.0, effective_timeout),
            read=effective_timeout,
            write=effective_timeout,
            pool=5.0,
        )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "2h",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_thread": 8,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            self.request_count += 1
            with httpx.Client(timeout=client_timeout) as client:
                res = client.post(f"{self.base_url}/api/generate", json=payload)
                res.raise_for_status()
                data = res.json()

            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            input_tokens = data.get("prompt_eval_count")
            output_tokens = data.get("eval_count")

            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OllamaAdapter",
                model=self.model,
                task=task,
                success=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            return data.get("response", "").strip()
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OllamaAdapter",
                model=self.model,
                task=task,
                success=False,
                error=str(e),
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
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
            connect=min(5.0, effective_timeout),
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

        if max_tokens is not None:
            num_predict = max_tokens
        else:
            num_predict = 1024 if "qwen3" in self.model or "think" in self.model else 512

        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": augmented_system,
            "stream": False,
            "keep_alive": "2h",
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_thread": 8,
            },
        }

        try:
            self.request_count += 1
            with httpx.Client(timeout=client_timeout) as client:
                res = client.post(f"{self.base_url}/api/generate", json=payload)
                res.raise_for_status()
                data = res.json()
                raw_text = data.get("response", "{}").strip()

            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            input_tokens = data.get("prompt_eval_count")
            output_tokens = data.get("eval_count")

            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OllamaAdapter",
                model=self.model,
                task=task,
                success=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)

            clean_text = raw_text
            if "<think>" in clean_text:
                import re
                clean_text = re.sub(r"<think>.*?</think>", "", clean_text, flags=re.DOTALL).strip()

            # Strip markdown code fences e.g. ```json ... ``` or ``` ... ```
            if clean_text.startswith("```"):
                import re
                clean_text = re.sub(r"^```(?:json)?\s*", "", clean_text)
                clean_text = re.sub(r"\s*```$", "", clean_text)
                clean_text = clean_text.strip()

            try:
                return response_model.model_validate_json(clean_text)
            except Exception as e:
                logger.warning(f"Ollama raw JSON validation failed, attempting substring extraction: {e}")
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
            telemetry = LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 2),
                provider="OllamaAdapter",
                model=self.model,
                task=task,
                success=False,
                error=str(e),
                requested_max_tokens=max_tokens,
                timeout_s=effective_timeout,
                estimated_cost_usd=0.0,
            )
            self.record_telemetry(telemetry)
            raise
