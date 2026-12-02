import pytest
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    PrivacyMode,
    TaskType,
    BlockedAIProviderError,
    TaskRoutingRule,
)


class DummyUnhealthyProvider(LLMProvider):
    def health_check(self) -> bool:
        return False
    def generate_text(self, prompt, **kwargs):
        raise RuntimeError("Unhealthy")
    def generate_structured(self, prompt, response_model, **kwargs):
        raise RuntimeError("Unhealthy")


def test_privacy_mode_local_only_blocks_remote():
    router = ModelRouter(privacy_mode=PrivacyMode.LOCAL_ONLY)
    router.register_provider("mock", MockProvider())
    router.register_provider("gemini", MockProvider())

    # Mock is local -> allowed
    p = router.get_provider_for_task(TaskType.NAVIGATION, preferred_provider="mock")
    assert p is not None

    # Gemini is remote -> strictly blocked under LOCAL_ONLY
    with pytest.raises(BlockedAIProviderError) as exc_info:
        router.get_provider_for_task(TaskType.NAVIGATION, preferred_provider="gemini")
    assert "LOCAL_ONLY" in str(exc_info.value)


def test_fallback_escalation_when_primary_unhealthy():
    router = ModelRouter(privacy_mode=PrivacyMode.APPROVED_CLOUD_ONLY)
    
    unhealthy_gemini = DummyUnhealthyProvider()
    healthy_mock = MockProvider(default_text="Fallback response")
    
    router.register_provider("gemini", unhealthy_gemini)
    router.register_provider("mock", healthy_mock)
    
    # Configure task routing rule with fallback
    rule = TaskRoutingRule(
        task=TaskType.NAVIGATION,
        preferred_provider="gemini",
        fallback_provider="mock",
    )
    router.configure_routing_policy([rule])
    
    # Resolving navigation provider should escalate to mock
    resolved = router.get_provider_for_task(TaskType.NAVIGATION)
    assert resolved == healthy_mock
    
    # Verify fallback event was logged
    assert len(router.fallback_history) == 1
    event = router.fallback_history[0]
    assert event.primary_provider == "gemini"
    assert event.fallback_provider == "mock"
    assert "unavailable or unhealthy" in event.reason


def test_fallback_event_recorded_accurately():
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    router.register_provider("primary", DummyUnhealthyProvider())
    router.register_provider("mock", MockProvider())
    
    router.set_task_rule(
        task=TaskType.CONVERSATION,
        preferred_provider="primary",
        fallback_provider="mock"
    )
    
    resolved = router.get_provider_for_task(TaskType.CONVERSATION)
    assert resolved is not None
    assert len(router.fallback_history) == 1
    assert router.fallback_history[0].task == "CONVERSATION"
