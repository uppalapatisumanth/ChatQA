import pytest
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    PrivacyMode,
    TaskType,
    TaskProfile,
    BlockedAIProviderError,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.configuration.credentials import GEMINI_MODEL


def test_task_profile_selection():
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    mock_fast = MockProvider()
    mock_strong = MockProvider()
    
    router.register_provider("mock", mock_fast)
    router.register_provider("gemini", GeminiAdapter(api_key=None, model=GEMINI_MODEL))

    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="mock",
        profile=TaskProfile.REALTIME_FAST,
    )
    router.set_task_rule(
        task=TaskType.DEFECT_SYNTHESIS,
        preferred_provider="mock",
        profile=TaskProfile.REASONING_STRONG,
    )

    p_fast = router.get_provider_for_task(TaskType.NAVIGATION)
    p_strong = router.get_provider_for_task(TaskType.DEFECT_SYNTHESIS)

    assert p_fast is not None
    assert p_strong is not None


def test_multi_step_fallback_chain():
    import os
    from unittest.mock import patch

    # Isolate from any real GEMINI_API_KEY set in the environment by prior tests
    # (api_key=None must result in an unhealthy, unconfigured adapter)
    with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
        router = ModelRouter(privacy_mode=PrivacyMode.MIXED)

        # Register an unhealthy cloud provider and a healthy local mock
        unhealthy_cloud = GeminiAdapter(api_key=None, model=GEMINI_MODEL)  # No key -> unhealthy
        healthy_mock = MockProvider()

        router.register_provider("gemini_fast", unhealthy_cloud)
        router.register_provider("gemini_strong", unhealthy_cloud)
        router.register_provider("mock_local", healthy_mock)

        router.set_task_rule(
            task=TaskType.NAVIGATION,
            preferred_provider="gemini_fast",
            fallback_chain=["gemini_strong", "mock_local"],
        )

        resolved = router.get_provider_for_task(TaskType.NAVIGATION)
        assert resolved == healthy_mock
        assert len(router.fallback_history) >= 1
        assert router.fallback_history[-1].fallback_provider == "mock_local"


def test_local_only_blocks_cloud_profile():
    router = ModelRouter(privacy_mode=PrivacyMode.LOCAL_ONLY)
    router.register_provider("gemini", GeminiAdapter(api_key="secret", model=GEMINI_MODEL))

    with pytest.raises(BlockedAIProviderError):
        router.get_provider_for_task(TaskType.CONVERSATION, preferred_provider="gemini")
