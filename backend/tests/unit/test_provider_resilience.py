"""
Unit Tests for Milestone 7.5: Provider Resilience and Circuit Breaker.

Verifies:
1. 429 rate-limit error classification and cooldown calculation.
2. Immediate cooldown activation and exclusion of cooled-down provider from routing.
3. Automatic provider re-enablement after cooldown expiration.
4. Error categorization (TIMEOUT, MALFORMED_OUTPUT, AUTHENTICATION, NETWORK_UNAVAILABLE).
5. Detailed fallback telemetry fields (preferred_provider, fallback_provider, final_provider, etc.).
6. AutonomousQAAgent provider-agnostic fallback during runtime 429 failure.
"""
import time
import pytest
from backend.app.domain.models.agent_state import AgentActionRecord, AgentAction, AgentActionType
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    PrivacyMode,
    TaskProfile,
    TaskType,
    ProviderFailureCategory,
    classify_provider_error,
)


class DummyFailingProvider(LLMProvider):
    def __init__(self, error_to_raise: Exception, is_healthy: bool = True):
        super().__init__()
        self.error_to_raise = error_to_raise
        self._healthy = is_healthy
        self.model = "dummy-failing-v1"

    def generate_text(self, prompt: str, **kwargs) -> str:
        raise self.error_to_raise

    def generate_structured(self, prompt: str, response_model, **kwargs):
        raise self.error_to_raise

    def health_check(self) -> bool:
        return self._healthy


def test_classify_429_rate_limit_error():
    """Verify HTTP 429 errors are classified with appropriate cooldown."""
    err = Exception("429 Resource has been exhausted (e.g. check quota). Please retry in 35s.")
    category, cooldown_s, reason = classify_provider_error(err)

    assert category == ProviderFailureCategory.RATE_LIMIT_429
    assert cooldown_s == 35.0
    assert "429" in reason or "quota" in reason.lower()


def test_classify_other_error_categories():
    """Verify classification of timeout, malformed JSON, auth, and network errors."""
    # Timeout
    cat, cd, _ = classify_provider_error(TimeoutError("Request timed out after 30s"))
    assert cat == ProviderFailureCategory.TIMEOUT
    assert cd == 30.0

    # Malformed JSON
    cat, cd, _ = classify_provider_error(ValueError("Failed to parse response into JSON schema"))
    assert cat == ProviderFailureCategory.MALFORMED_OUTPUT
    assert cd == 5.0

    # Authentication
    cat, cd, _ = classify_provider_error(Exception("401 Unauthorized: Invalid API key"))
    assert cat == ProviderFailureCategory.AUTHENTICATION
    assert cd == 300.0

    # Network Unavailable
    cat, cd, _ = classify_provider_error(ConnectionError("Connection refused by endpoint"))
    assert cat == ProviderFailureCategory.NETWORK_UNAVAILABLE
    assert cd == 45.0


def test_circuit_breaker_cooldown_and_fallback():
    """Verify that recording a 429 puts provider in cooldown and skips it on next call."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    failing_cloud = DummyFailingProvider(
        error_to_raise=Exception("429 Quota exceeded. retry in 15s"),
        is_healthy=True,
    )
    mock_healthy = MockProvider()

    router.register_provider("cloud_primary", failing_cloud)
    router.register_provider("local_fallback", mock_healthy)

    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="cloud_primary",
        fallback_chain=["local_fallback"],
        profile=TaskProfile.REALTIME_FAST,
    )

    # Initial resolve selects primary (it is healthy and not yet in cooldown)
    resolved, meta = router.resolve_for_role(TaskProfile.REALTIME_FAST)
    assert resolved == failing_cloud
    assert meta["selected_provider"] == "DummyFailingProvider"
    assert not router.is_provider_in_cooldown("cloud_primary")

    # Simulate runtime failure
    next_p, next_key, updated_meta = router.handle_runtime_failure(
        role=TaskProfile.REALTIME_FAST,
        failed_provider_key="cloud_primary",
        error=Exception("429 Quota exceeded. retry in 15s"),
    )

    assert next_p == mock_healthy
    assert next_key == "local_fallback"
    assert updated_meta["final_provider"] == "MockProvider"
    assert updated_meta["failure_category"] == ProviderFailureCategory.RATE_LIMIT_429.value
    assert router.is_provider_in_cooldown("cloud_primary")

    # Next call during cooldown MUST immediately bypass cloud_primary and return local_fallback
    subsequent_p, subsequent_meta = router.resolve_for_role(TaskProfile.REALTIME_FAST)
    assert subsequent_p == mock_healthy
    assert subsequent_meta["selected_provider"] == "MockProvider"
    assert subsequent_meta["fallback_provider"] == "local_fallback"
    assert "cooldown" in subsequent_meta["fallback_reason"].lower()


def test_cooldown_automatic_expiry():
    """Verify that a provider re-enables automatically after its cooldown expires."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    failing_cloud = DummyFailingProvider(
        error_to_raise=Exception("503 Service Unavailable"),
        is_healthy=True,
    )
    router.register_provider("cloud_primary", failing_cloud)

    # Manually place provider in short 0.1s cooldown
    router._cooldowns["cloud_primary"] = time.time() + 0.1
    router._cooldown_reasons["cloud_primary"] = "Short test cooldown"

    assert router.is_provider_in_cooldown("cloud_primary") is True
    assert router.is_provider_available("cloud_primary") is False

    # Wait for cooldown to expire
    time.sleep(0.15)

    assert router.is_provider_in_cooldown("cloud_primary") is False
    assert router.is_provider_available("cloud_primary") is True


def test_success_resets_cooldown():
    """Verify that record_provider_success clears active cooldown."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    router._cooldowns["gemini"] = time.time() + 60.0
    router._cooldown_reasons["gemini"] = "RATE_LIMIT_429"

    assert router.is_provider_in_cooldown("gemini") is True
    router.record_provider_success("gemini")
    assert router.is_provider_in_cooldown("gemini") is False


def test_telemetry_fields_isolation():
    """Verify telemetry fields clearly distinguish preferred, fallback, and final models."""
    rec = AgentActionRecord(
        step_id=1,
        timestamp="2026-09-08T19:00:00Z",
        page_url="http://test",
        page_title="Test",
        screen_type="LOGIN",
        action=AgentAction(action_type=AgentActionType.BROWSER_WAIT),
        provider="MockProvider",
        model="mock-agent",
        is_mock=True,
        latency_ms=12.5,
        execution_success=True,
        preferred_provider="GeminiAdapter",
        preferred_model="gemini-2.5-flash",
        fallback_provider="OllamaAdapter",
        fallback_model="qwen2.5-coder:7b",
        fallback_reason="HTTP 429 quota exceeded (cooldown: 60s)",
        failure_reason="HTTP 429 quota exceeded",
        failure_category="RATE_LIMIT_429",
        final_provider="OllamaAdapter",
        final_model="qwen2.5-coder:7b",
    )

    data = rec.model_dump()
    assert data["preferred_provider"] == "GeminiAdapter"
    assert data["preferred_model"] == "gemini-2.5-flash"
    assert data["fallback_provider"] == "OllamaAdapter"
    assert data["failure_category"] == "RATE_LIMIT_429"
    assert data["final_provider"] == "OllamaAdapter"
    assert data["provider"] == "MockProvider"


# ---------------------------------------------------------------------------
# Phase 9B Provider-Aware Timeout & Multi-Alias Resolution Regressions
# ---------------------------------------------------------------------------

def test_provider_timeout_honored_and_budget_bounded():
    """Verify provider.timeout_seconds is honored (not capped at 30s) and bounded by execution budget."""
    from backend.app.domain.models.execution_budget import ExecutionBudgetConfig, ExecutionBudgetTracker

    # Case 1: Provider specifies 120s, step budget is 180s, scenario is 800s -> 120s (not 30s!)
    cfg1 = ExecutionBudgetConfig(
        llm_timeout_seconds=30.0,
        step_timeout_seconds=180.0,
        scenario_timeout_seconds=800.0,
    )
    tracker1 = ExecutionBudgetTracker(config=cfg1, wall_start=time.time())
    tracker1.start_step(step_id=0)
    eff_timeout1 = tracker1.effective_llm_timeout(provider_timeout=120.0)
    assert eff_timeout1 == 120.0, f"Expected 120.0s, got {eff_timeout1}s (should not cap at 30s)"

    # Case 2: Provider specifies 120s, step budget is 60s, scenario is 800s -> bounded to 60s
    cfg2 = ExecutionBudgetConfig(
        llm_timeout_seconds=30.0,
        step_timeout_seconds=60.0,
        scenario_timeout_seconds=800.0,
    )
    tracker2 = ExecutionBudgetTracker(config=cfg2, wall_start=time.time())
    tracker2.start_step(step_id=0)
    eff_timeout2 = tracker2.effective_llm_timeout(provider_timeout=120.0)
    assert 58.0 <= eff_timeout2 <= 60.0, f"Expected ~60.0s, got {eff_timeout2}s"

    # Case 3: Provider timeout is None -> falls back to config default (30s) subject to budget
    eff_timeout3 = tracker1.effective_llm_timeout(provider_timeout=None)
    assert eff_timeout3 == 30.0, f"Expected default 30.0s, got {eff_timeout3}s"


def test_aliases_share_circuit_breaker_cooldown():
    """Verify that alias keys referencing the same provider instance share cooldown state."""
    from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider

    shared_instance = MockProvider()
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=shared_instance)
    router.register_provider("ollama", shared_instance)
    router.register_provider("ollama_fast", shared_instance)
    router.register_provider("ollama_strong", shared_instance)

    assert router.is_provider_in_cooldown("ollama_fast") is False
    assert router.is_provider_in_cooldown("default") is False

    # Failure on "ollama_fast" should trip cooldown for all aliases of shared_instance
    router.record_provider_failure("ollama_fast", TimeoutError("Request timed out"))

    assert router.is_provider_in_cooldown("ollama_fast") is True
    assert router.is_provider_in_cooldown("ollama") is True
    assert router.is_provider_in_cooldown("ollama_strong") is True
    assert router.is_provider_in_cooldown("default") is True


def test_same_instance_aliases_never_act_as_failover():
    """Verify that failing provider instance cannot fail over to another alias of itself."""
    from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
    from backend.app.infrastructure.llm.router import BlockedAIProviderError

    shared_instance = MockProvider()
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=shared_instance)
    router.register_provider("ollama", shared_instance)
    router.register_provider("ollama_fast", shared_instance)
    router.register_provider("default", shared_instance)

    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="ollama_fast",
        fallback_provider="ollama",
        fallback_chain=["ollama_fast", "ollama", "default"],
    )

    # When ollama_fast fails and no independent provider exists, it must raise BlockedAIProviderError
    with pytest.raises(BlockedAIProviderError) as exc_info:
        router.handle_runtime_failure(
            role=TaskProfile.REALTIME_FAST,
            failed_provider_key="ollama_fast",
            error=TimeoutError("Local timeout"),
            task_name="NORMAL_BROWSER_DECISION",
        )
    assert "No available healthy fallback provider" in str(exc_info.value)


def test_independent_fallback_provider_remains_eligible():
    """Verify that an independent healthy provider (e.g. Gemini) remains eligible when Ollama fails."""
    from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider

    ollama_mock = MockProvider()
    gemini_mock = MockProvider()

    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=ollama_mock)
    router.register_provider("ollama_fast", ollama_mock)
    router.register_provider("gemini_fast", gemini_mock)

    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="ollama_fast",
        fallback_provider="gemini_fast",
        fallback_chain=["ollama_fast", "gemini_fast"],
    )

    fb_provider, fb_key, meta = router.handle_runtime_failure(
        role=TaskProfile.REALTIME_FAST,
        failed_provider_key="ollama_fast",
        error=TimeoutError("Ollama timeout"),
        task_name="NORMAL_BROWSER_DECISION",
    )
    assert fb_provider is gemini_mock
    assert fb_key == "gemini_fast"


def test_resolve_for_role_reports_semantic_key():
    """Verify resolve_for_role returns semantic configured key (e.g. ollama_fast) instead of default."""
    from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider

    shared_instance = MockProvider()
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=shared_instance)
    router.register_provider("ollama_fast", shared_instance)
    router.register_provider("ollama", shared_instance)

    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="ollama_fast",
        fallback_provider=None,
    )

    p, meta = router.resolve_for_role(role=TaskProfile.REALTIME_FAST, task_name="NAVIGATION")
    assert p is shared_instance
    assert meta["provider_key"] == "ollama_fast", f"Expected 'ollama_fast', got '{meta['provider_key']}'"
