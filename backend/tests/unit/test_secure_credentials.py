"""
Unit tests for Secure Multi-Provider Credentials, Masking, OpenRouterAdapter, and Routing Fallback.
"""
import os
import pytest
from unittest.mock import patch, MagicMock
from pydantic import BaseModel

from backend.app.configuration.credentials import (
    get_credential,
    is_credential_configured,
    load_project_env,
    mask_credential,
    sanitize_text,
)
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.openrouter_adapter import OpenRouterAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    PrivacyMode,
    TaskType,
    TaskProfile,
    BlockedAIProviderError,
)


class DummyAction(BaseModel):
    action: str
    confidence: float


# ---------------------------------------------------------------------------
# 1. Credential Loading & Masking Tests
# ---------------------------------------------------------------------------

def test_missing_credentials_safe_defaults():
    """Missing credentials return None and do not raise errors."""
    with patch.dict(os.environ, {}, clear=True):
        assert get_credential("NON_EXISTENT_KEY_123") is None
        assert not is_credential_configured("NON_EXISTENT_KEY_123")
        assert mask_credential(None) == "[NOT CONFIGURED]"
        assert mask_credential("") == "[NOT CONFIGURED]"
        assert mask_credential("   ") == "[NOT CONFIGURED]"


def test_credential_masking_never_exposes_secrets():
    """mask_credential must return REDACTED and never show secret characters."""
    sample_key = "sk-openrouter-secret-key-abcdef123456"
    masked = mask_credential(sample_key)
    assert masked == "[CONFIGURED - REDACTED]"
    assert "sk-" not in masked
    assert "abcdef" not in masked
    assert "123456" not in masked


def test_sanitize_text_redacts_credentials():
    """sanitize_text must redact secret keys and Bearer tokens."""
    dummy_key = "super-secret-cloud-token-999"
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": dummy_key}):
        error_msg = f"HTTP 401: Unauthorized access with key {dummy_key} and Bearer abcdef1234567890"
        sanitized = sanitize_text(error_msg, extra_secrets=[dummy_key])
        assert dummy_key not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized
        assert "Bearer [REDACTED_API_KEY]" in sanitized


# ---------------------------------------------------------------------------
# 2. OpenRouterAdapter Tests
# ---------------------------------------------------------------------------

def test_openrouter_adapter_unconfigured_safe():
    """Unconfigured OpenRouterAdapter returns False on health_check without crashing."""
    adapter = OpenRouterAdapter(api_key=None)
    assert adapter.health_check() is False

    with pytest.raises(ValueError, match="OpenRouter API key is not configured"):
        adapter.generate_text("Hello")

    # Check telemetry recorded failure without secrets
    telemetry = adapter.get_last_telemetry()
    assert telemetry is not None
    assert telemetry.success is False
    assert telemetry.provider == "OpenRouterAdapter"


def test_openrouter_adapter_error_sanitization():
    """OpenRouterAdapter must sanitize secrets when an HTTP exception occurs."""
    dummy_secret = "or-secret-xyz-77777777"
    adapter = OpenRouterAdapter(api_key=dummy_secret)

    with patch("httpx.Client.post", side_effect=Exception(f"Connection error with Authorization: Bearer {dummy_secret}")):
        with pytest.raises(RuntimeError) as exc_info:
            adapter.generate_text("Hello world")

        err_str = str(exc_info.value)
        assert dummy_secret not in err_str
        assert "[REDACTED_API_KEY]" in err_str


def test_openrouter_adapter_structured_parsing():
    """OpenRouterAdapter structured generation properly validates response model."""
    adapter = OpenRouterAdapter(api_key="mock-key-for-test")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"action": "browser_click", "confidence": 0.95}'
                }
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20}
    }

    with patch("httpx.Client.post", return_value=mock_resp):
        action = adapter.generate_structured(
            prompt="Choose action",
            response_model=DummyAction,
        )
        assert action.action == "browser_click"
        assert action.confidence == 0.95

    telemetry = adapter.get_last_telemetry()
    assert telemetry is not None
    assert telemetry.success is True
    assert telemetry.input_tokens == 100
    assert telemetry.output_tokens == 20


# ---------------------------------------------------------------------------
# 3. GeminiAdapter Security Tests
# ---------------------------------------------------------------------------

def test_gemini_adapter_unconfigured_safe():
    """GeminiAdapter without keys does not crash and reports health_check=False."""
    with patch.dict(os.environ, {}, clear=True):
        adapter = GeminiAdapter(api_key=None)
        assert adapter.health_check() is False

        with pytest.raises(ValueError, match="Gemini API key is not configured"):
            adapter.generate_text("Ping")


def test_gemini_adapter_error_sanitization():
    """GeminiAdapter sanitizes keys in caught exceptions."""
    dummy_key = "gemini-secret-token-8888"
    adapter = GeminiAdapter(api_key=dummy_key)

    with patch.object(adapter, "_genai_client") as mock_client:
        mock_client.models.generate_content.side_effect = Exception(f"Failed call with key={dummy_key}")
        with pytest.raises(RuntimeError) as exc_info:
            adapter.generate_text("Test prompt")

        err_str = str(exc_info.value)
        assert dummy_key not in err_str
        assert "[REDACTED_API_KEY]" in err_str


# ---------------------------------------------------------------------------
# 4. ModelRouter Multi-Cloud Fallback Tests
# ---------------------------------------------------------------------------

def test_router_gemini_to_openrouter_to_ollama_fallback():
    """ModelRouter falls back from Gemini -> OpenRouter -> Ollama/Mock cleanly."""
    with patch.dict(os.environ, {}, clear=True):
        router = ModelRouter(privacy_mode=PrivacyMode.MIXED)

        # 1. Unhealthy Gemini
        gemini_unhealthy = GeminiAdapter(api_key=None)
        # 2. Unhealthy OpenRouter
        openrouter_unhealthy = OpenRouterAdapter(api_key=None)
        # 3. Healthy Mock
        mock_healthy = MockProvider()

        router.register_provider("gemini_fast", gemini_unhealthy)
        router.register_provider("openrouter_fast", openrouter_unhealthy)
        router.register_provider("mock_fallback", mock_healthy)

        router.set_task_rule(
            task=TaskType.NAVIGATION,
            preferred_provider="gemini_fast",
            fallback_chain=["openrouter_fast", "mock_fallback"],
            profile=TaskProfile.REALTIME_FAST,
        )

        resolved, meta = router.resolve_for_role(TaskProfile.REALTIME_FAST)
        assert resolved == mock_healthy
        assert meta["selected_provider"] == "MockProvider"
        assert meta["fallback_provider"] == "mock_fallback"
        assert len(router.fallback_history) >= 1
