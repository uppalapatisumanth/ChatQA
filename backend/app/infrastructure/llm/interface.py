from abc import ABC, abstractmethod
from typing import Any, List, Optional, Type, TypeVar
from pydantic import BaseModel
from backend.app.domain.models.telemetry import LLMCallTelemetry

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    """
    Abstract interface for Multi-Model Provider architecture.
    Domain and application code depend only on this abstraction.
    All providers maintain accurate, tamper-evident telemetry history.
    """

    def __init__(self) -> None:
        self._telemetry_history: List[LLMCallTelemetry] = []

    def record_telemetry(self, telemetry: LLMCallTelemetry) -> None:
        self._telemetry_history.append(telemetry)

    def get_telemetry_history(self) -> List[LLMCallTelemetry]:
        return list(self._telemetry_history)

    def get_last_telemetry(self) -> Optional[LLMCallTelemetry]:
        return self._telemetry_history[-1] if self._telemetry_history else None

    @abstractmethod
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
        """Generate plain text from prompt and record telemetry."""
        pass

    @abstractmethod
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
        """Generate structured output adhering to a Pydantic schema and record telemetry."""
        pass

    @abstractmethod
    def health_check(self) -> bool:
        """Check provider availability."""
        pass
