import datetime
import json
import time
from typing import Any, Callable, Optional, Type, TypeVar
from pydantic import BaseModel
from backend.app.domain.models.telemetry import LLMCallTelemetry
from backend.app.infrastructure.llm.interface import LLMProvider

T = TypeVar("T", bound=BaseModel)


class MockProvider(LLMProvider):
    """
    Deterministic provider adapter for offline tests and verification.
    Accepts pre-configured canned responses or dynamic handler callbacks.
    Explicitly labeled as MockProvider in telemetry.
    """

    def __init__(self, default_text: Any = "Mock response", canned_actions: Optional[list[Any]] = None):
        super().__init__()
        if isinstance(default_text, list):
            self.default_text = "Mock response"
            self.canned_actions = list(default_text)
        else:
            self.default_text = default_text
            self.canned_actions = list(canned_actions) if canned_actions is not None else []
        self.structured_handlers: dict[str, Callable[[str], dict[str, Any]]] = {}
        self.text_handlers: list[Callable[[str], Optional[str]]] = []
        self.call_history: list[dict[str, Any]] = []

    def register_structured_handler(
        self, model_name, handler: Callable[[str], Any]
    ) -> None:
        """Register a handler for a structured model. model_name can be a class or a string."""
        key = model_name.__name__ if hasattr(model_name, "__name__") else str(model_name)
        self.structured_handlers[key] = handler


    def add_text_handler(self, handler: Callable[[str], Optional[str]]) -> None:
        self.text_handlers.append(handler)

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
        self.call_history.append({"type": "text", "prompt": prompt, "system": system_prompt})
        
        result_text = self.default_text
        for handler in self.text_handlers:
            res = handler(prompt)
            if res is not None:
                result_text = res
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.record_telemetry(
            LLMCallTelemetry(
                request_start=req_start,
                request_end=req_end,
                latency_ms=round(latency_ms, 3),
                provider="MockProvider",
                model="deterministic-rule-engine",
                task=task,
                success=True,
                input_tokens=len(prompt.split()),
                output_tokens=len(result_text.split()),
                requested_max_tokens=max_tokens,
                timeout_s=timeout,
                estimated_cost_usd=0.0,
            )
        )
        return result_text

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
        self.call_history.append({
            "type": "structured",
            "model": response_model.__name__,
            "prompt": prompt,
            "system": system_prompt,
        })
        handler = self.structured_handlers.get(response_model.__name__)
        if not handler and response_model.__name__ == "CompactAgentAction":
            handler = self.structured_handlers.get("AgentAction")
        
        try:
            if handler:
                data = handler(prompt)
                if isinstance(data, response_model):
                    res = data
                elif hasattr(data, "model_dump"):
                    res = data
                else:
                    res = response_model.model_validate(data)
            elif getattr(self, "canned_actions", None) and response_model.__name__ in ("AgentAction", "CompactAgentAction"):
                action = self.canned_actions.pop(0)
                if response_model.__name__ == "CompactAgentAction":
                    if hasattr(action, "action_type"):
                        res = response_model.model_validate({
                            "action": action.action_type.value if hasattr(action.action_type, "value") else str(action.action_type),
                            "input": getattr(action, "input_value", getattr(action, "input", None)),
                            "target": getattr(action, "target_hint", getattr(action, "target", None)),
                            "reasoning": getattr(action, "reasoning", ""),
                            "confidence": getattr(action, "confidence", 1.0),
                            "semantic_request": getattr(action, "semantic_request", None),
                        })
                    elif isinstance(action, dict):
                        res = response_model.model_validate(action)
                    else:
                        res = action
                else:
                    res = action
            elif response_model.__name__ in ("AgentAction", "CompactAgentAction"):
                if response_model.__name__ == "CompactAgentAction":
                    res = response_model.model_validate({
                        "action": "control_finish_pass",
                        "reasoning": "Mock autonomous decision: verified requirements and finished pass.",
                        "confidence": 1.0,
                    })
                else:
                    from backend.app.domain.models.agent_state import AgentAction, AgentActionType
                    res = AgentAction(
                        action_type=AgentActionType.CONTROL_FINISH_PASS,
                        reasoning="Mock autonomous decision: verified requirements and finished pass.",
                        confidence=1.0,
                        evidence_note="Mock verified booking confirmation.",
                    )
            elif response_model.__name__ == "RequirementInterpretationResult":
                import re
                reqs = []
                lines = prompt.splitlines()
                req_lines = [l for l in lines if re.match(r"^\s*REQ-\d+:", l)]
                for idx, rl in enumerate(req_lines, start=1):
                    txt = rl.split(":", 1)[1].strip() if ":" in rl else rl
                    reqs.append({
                        "requirement_id": f"REQ-{idx}",
                        "requirement_text": txt,
                        "required_facts": [],
                        "procedural_obligations": [],
                        "requires_summary_review": False,
                        "requires_explicit_confirmation": False,
                        "confidence": 1.0,
                        "ambiguity": None,
                    })
                res = response_model.model_validate({"requirements": reqs})
            elif response_model.__name__ == "NavigationReadinessDecision":
                from backend.app.domain.models.navigation import ScreenClassification, ChatReadinessState
                res = response_model.model_validate({
                    "screen_classification": ScreenClassification.CHAT_ACTIVE,
                    "chat_readiness": ChatReadinessState.READY,
                    "candidate_element_refs": [],
                    "recommended_action": "finish_navigation",
                    "input_text": None,
                    "confidence": 1.0,
                    "reasoning": "Mock autonomous navigation: chat active and ready.",
                })
            else:
                # Fallback: create default instance if possible
                res = response_model.model_validate({})

            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=req_end,
                    latency_ms=round(latency_ms, 3),
                    provider="MockProvider",
                    model="deterministic-rule-engine",
                    task=task,
                    success=True,
                    input_tokens=len(prompt.split()),
                    output_tokens=len(str(res).split()),
                    requested_max_tokens=max_tokens,
                    timeout_s=timeout,
                    estimated_cost_usd=0.0,
                )
            )
            return res
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            req_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.record_telemetry(
                LLMCallTelemetry(
                    request_start=req_start,
                    request_end=req_end,
                    latency_ms=round(latency_ms, 3),
                    provider="MockProvider",
                    model="deterministic-rule-engine",
                    task=task,
                    success=False,
                    error=str(e),
                    requested_max_tokens=max_tokens,
                    timeout_s=timeout,
                    estimated_cost_usd=0.0,
                )
            )
            if handler:
                raise
            raise ValueError(
                f"No mock handler registered for structured response model '{response_model.__name__}'."
            )

    def health_check(self) -> bool:
        return True
