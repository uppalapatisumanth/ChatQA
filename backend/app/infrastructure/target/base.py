from abc import ABC, abstractmethod
from typing import Optional
from backend.app.domain.models.conversation import BotObservation


class TargetAdapter(ABC):
    """
    Abstract interface for browser/target automation.
    Playwright = Hands.
    Contains NO business logic, NO assertions, NO hardcoded conversation scripts.
    """

    @abstractmethod
    def start(self, headless: bool = True) -> None:
        """Launch browser and initialize target context."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Close browser and clean up resources."""
        pass

    @abstractmethod
    def navigate(self, url: str) -> None:
        """Navigate to target chatbot URL."""
        pass

    @abstractmethod
    def send_message(self, message: str) -> None:
        """Type and send a message in the chatbot UI."""
        pass

    @abstractmethod
    def observe_response(self, timeout_seconds: float = 15.0) -> BotObservation:
        """Wait for and capture the latest response from the chatbot."""
        pass

    @abstractmethod
    def capture_screenshot(self) -> bytes:
        """Capture screenshot of the current page/widget state."""
        pass

    @abstractmethod
    def get_dom_snapshot(self) -> str:
        """Retrieve sanitized snapshot of the chat DOM container."""
        pass
