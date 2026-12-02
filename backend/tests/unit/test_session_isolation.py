"""
Phase 5 — Session Isolation & State Hygiene Tests.

24+ test cases covering:
  - BrowserContext creation and teardown
  - Cookie isolation between scenarios
  - LocalStorage / sessionStorage isolation
  - Cache / service worker hygiene via context closure
  - QA memory isolation (AgentState per execution)
  - Execution identity uniqueness (session_id, browser_context_id, execution_id)
  - Authentication state opt-in (ISOLATED_ANONYMOUS default, ISOLATED_AUTHENTICATED opt-in)
  - Evidence isolation (evidence tied to correct execution)
  - Parallel safety (no mutable global state)
  - Failure-safe teardown on all terminal outcomes
  - Context creation API lifecycle
  - No domain-specific logic

All tests use deterministic Playwright mocks. No external sites.
"""
import uuid
import time
import pytest
from unittest.mock import MagicMock, patch, PropertyMock, call

from backend.app.domain.models.session import (
    AuthMode,
    SessionConfig,
    SessionContext,
    SessionTeardownResult,
)
from backend.app.domain.models.agent_state import (
    AgentState,
    QATestMemory,
    StopCondition,
    AgentExecutionResult,
)
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_browser():
    """Create a mock Browser with new_context support."""
    browser = MagicMock()
    contexts_created = []

    def _new_context(**kwargs):
        ctx = MagicMock()
        ctx._options = kwargs
        ctx_page = MagicMock()
        ctx_page.close = MagicMock()
        ctx_page.goto = MagicMock()
        ctx_page.query_selector_all = MagicMock(return_value=[])
        ctx_page.query_selector = MagicMock(return_value=None)
        ctx_page.wait_for_selector = MagicMock()
        ctx_page.screenshot = MagicMock(return_value=b"png")
        ctx_page.frames = []
        ctx_page.main_frame = MagicMock()
        ctx.new_page = MagicMock(return_value=ctx_page)
        ctx.close = MagicMock()
        ctx.cookies = MagicMock(return_value=[])
        ctx.clear_cookies = MagicMock()
        contexts_created.append(ctx)
        return ctx

    browser.new_context = MagicMock(side_effect=_new_context)
    browser.close = MagicMock()
    browser._contexts_created = contexts_created
    return browser


def _make_adapter_with_mock_browser():
    """Create a PlaywrightAdapter with mocked Playwright/Browser internals."""
    adapter = PlaywrightAdapter()
    mock_browser = _make_mock_browser()
    adapter._playwright = MagicMock()
    adapter._browser = mock_browser
    # Simulate start() having created a default context
    default_ctx = mock_browser.new_context()
    adapter._context = default_ctx
    adapter._page = default_ctx.new_page()
    return adapter, mock_browser


# ===========================================================================
# Test 1-3: BrowserContext Creation and Teardown
# ===========================================================================

class TestBrowserContextLifecycle:
    """Requirement 1/8: Browser context per scenario with explicit lifecycle."""

    def test_create_context_returns_session(self):
        """create_context returns a SessionContext with unique IDs."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-001", scenario_id="sc-001")

        assert isinstance(session, SessionContext)
        assert session.execution_id == "exec-001"
        assert session.scenario_id == "sc-001"
        assert session.session_id.startswith("ses-")
        assert session.browser_context_id.startswith("ctx-")
        assert session.is_active is True
        assert session.closed_at is None

    def test_create_context_closes_previous(self):
        """Creating a new context closes the previous one."""
        adapter, browser = _make_adapter_with_mock_browser()

        session1 = adapter.create_context(execution_id="exec-001", scenario_id="sc-001")
        old_context = adapter._context

        session2 = adapter.create_context(execution_id="exec-002", scenario_id="sc-002")

        # Previous session must be closed
        assert session1.is_active is False
        assert session1.closed_at is not None
        # New session is active
        assert session2.is_active is True
        assert adapter.active_session is session2
        # IDs must differ
        assert session1.session_id != session2.session_id
        assert session1.browser_context_id != session2.browser_context_id

    def test_close_context_marks_session_closed(self):
        """close_context marks the session as closed and returns teardown result."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-001", scenario_id="sc-001")

        result = adapter.close_context()

        assert isinstance(result, SessionTeardownResult)
        assert result.success is True
        assert result.session_id == session.session_id
        assert result.browser_context_id == session.browser_context_id
        assert result.cookies_cleared is True
        assert result.storage_cleared is True
        assert result.service_workers_cleared is True
        assert session.is_active is False
        assert adapter.active_session is None

    def test_close_context_without_active_session(self):
        """close_context with no active session returns success gracefully."""
        adapter, _ = _make_adapter_with_mock_browser()
        adapter._active_session = None

        result = adapter.close_context()

        assert result.success is True
        assert result.session_id == "none"

    def test_create_context_requires_browser(self):
        """create_context raises RuntimeError if browser not started."""
        adapter = PlaywrightAdapter()
        adapter._browser = None

        with pytest.raises(RuntimeError, match="Browser not started"):
            adapter.create_context()


# ===========================================================================
# Test 4-6: Cookie Isolation
# ===========================================================================

class TestCookieIsolation:
    """Requirement 2: Cookies from scenario A do not appear in scenario B."""

    def test_separate_contexts_have_no_shared_cookies(self):
        """Two sequential create_context calls produce separate BrowserContexts."""
        adapter, browser = _make_adapter_with_mock_browser()

        session1 = adapter.create_context(execution_id="exec-A", scenario_id="sc-A")
        ctx1 = adapter._context

        adapter.close_context()

        session2 = adapter.create_context(execution_id="exec-B", scenario_id="sc-B")
        ctx2 = adapter._context

        # Contexts must be different objects
        assert ctx1 is not ctx2
        # First context was closed
        ctx1.close.assert_called()

    def test_context_close_destroys_cookies(self):
        """Closing a context destroys its cookies by closing the BrowserContext."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-A", scenario_id="sc-A")
        ctx = adapter._context

        adapter.close_context()

        ctx.close.assert_called_once()

    def test_new_context_starts_with_empty_state(self):
        """Each new BrowserContext has no inherited cookies or state."""
        adapter, browser = _make_adapter_with_mock_browser()

        # Simulate scenario A setting cookies
        adapter.create_context(execution_id="exec-A", scenario_id="sc-A")
        adapter.close_context()

        # Scenario B gets a fresh context
        adapter.create_context(execution_id="exec-B", scenario_id="sc-B")

        # Verify that browser.new_context was called (creating a fresh context)
        # The mock's new_context creates independent mock objects
        assert browser.new_context.call_count >= 3  # default + A + B


# ===========================================================================
# Test 7-9: LocalStorage / SessionStorage Isolation
# ===========================================================================

class TestStorageIsolation:
    """Requirement 3: localStorage and sessionStorage do not leak."""

    def test_localStorage_isolated_by_context(self):
        """BrowserContext closure guarantees localStorage destruction."""
        adapter, _ = _make_adapter_with_mock_browser()

        adapter.create_context(execution_id="exec-A", scenario_id="sc-A")
        ctx_a = adapter._context

        adapter.close_context()
        ctx_a.close.assert_called_once()

        adapter.create_context(execution_id="exec-B", scenario_id="sc-B")
        ctx_b = adapter._context

        # Different context objects = different storage
        assert ctx_a is not ctx_b

    def test_sessionStorage_isolated_by_context(self):
        """sessionStorage is per-BrowserContext in Playwright — verified by context separation."""
        adapter, _ = _make_adapter_with_mock_browser()

        adapter.create_context(execution_id="exec-1", scenario_id="sc-1")
        ctx_1 = adapter._context
        adapter.close_context()

        adapter.create_context(execution_id="exec-2", scenario_id="sc-2")
        ctx_2 = adapter._context

        assert ctx_1 is not ctx_2
        ctx_1.close.assert_called()

    def test_page_closed_before_context(self):
        """Page is closed before context to ensure storage flushed."""
        adapter, _ = _make_adapter_with_mock_browser()

        adapter.create_context(execution_id="exec-A", scenario_id="sc-A")
        page = adapter._page

        adapter.close_context()

        page.close.assert_called_once()


# ===========================================================================
# Test 10-11: Cache / Service Worker Hygiene
# ===========================================================================

class TestCacheServiceWorkerHygiene:
    """Requirement 4: Service worker and cache isolation via context closure."""

    def test_context_close_clears_service_workers(self):
        """Playwright BrowserContext.close() deregisters service workers."""
        adapter, _ = _make_adapter_with_mock_browser()
        adapter.create_context(execution_id="exec-A", scenario_id="sc-A")

        result = adapter.close_context()

        assert result.service_workers_cleared is True

    def test_teardown_result_captures_sw_failure(self):
        """If context.close() fails, service_workers_cleared = False."""
        adapter, _ = _make_adapter_with_mock_browser()
        adapter.create_context(execution_id="exec-A", scenario_id="sc-A")

        # Simulate context close failure
        adapter._context.close = MagicMock(side_effect=Exception("SW deregister failed"))

        result = adapter.close_context()

        assert result.success is False
        assert result.service_workers_cleared is False
        assert "SW deregister failed" in result.error


# ===========================================================================
# Test 12-14: QA Memory Isolation
# ===========================================================================

class TestQAMemoryIsolation:
    """Requirement 5: Application-level QA state cannot leak between scenarios."""

    def test_agent_state_per_execution(self):
        """Each execution creates a fresh AgentState with independent memory."""
        state_a = AgentState(
            execution_id="exec-A",
            requirements=["req-1"],
            goal="Goal A",
        )
        state_a.qa_memory.tracked_facts["name"] = MagicMock()
        state_a.conversation_history.append(MagicMock())

        state_b = AgentState(
            execution_id="exec-B",
            requirements=["req-2"],
            goal="Goal B",
        )

        # State B has clean memory
        assert len(state_b.qa_memory.tracked_facts) == 0
        assert len(state_b.conversation_history) == 0
        assert state_a.execution_id != state_b.execution_id

    def test_qa_memory_not_shared(self):
        """QATestMemory instances are independent per AgentState."""
        mem_a = QATestMemory()
        mem_a.bot_claims.append("claim-A")
        mem_a.final_confirmation_received = True

        mem_b = QATestMemory()

        assert len(mem_b.bot_claims) == 0
        assert mem_b.final_confirmation_received is False

    def test_conversation_history_isolation(self):
        """Conversation history lists are independent."""
        state_a = AgentState(execution_id="exec-A", goal="A")
        state_b = AgentState(execution_id="exec-B", goal="B")

        state_a.evidence_notes.append("note-A")

        assert len(state_b.evidence_notes) == 0


# ===========================================================================
# Test 15-17: Execution Identity Uniqueness
# ===========================================================================

class TestExecutionIdentity:
    """Requirement 6: Unique execution_id, session_id, browser_context_id."""

    def test_session_ids_unique(self):
        """Multiple SessionContext instances have unique IDs."""
        sessions = [SessionContext() for _ in range(10)]
        session_ids = {s.session_id for s in sessions}
        context_ids = {s.browser_context_id for s in sessions}

        assert len(session_ids) == 10
        assert len(context_ids) == 10

    def test_execution_id_propagated_to_session(self):
        """Execution ID is correctly propagated to the session."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-test-123", scenario_id="sc-test-456")

        assert session.execution_id == "exec-test-123"
        assert session.scenario_id == "sc-test-456"

    def test_session_ids_in_teardown_result(self):
        """Teardown result preserves session and context IDs."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-x", scenario_id="sc-x")

        result = adapter.close_context()

        assert result.session_id == session.session_id
        assert result.browser_context_id == session.browser_context_id


# ===========================================================================
# Test 18-19: Authentication State Opt-In
# ===========================================================================

class TestAuthenticationState:
    """Requirement 7: ISOLATED_ANONYMOUS default, ISOLATED_AUTHENTICATED opt-in."""

    def test_default_auth_mode_is_anonymous(self):
        """Default auth mode is ISOLATED_ANONYMOUS."""
        cfg = SessionConfig()
        assert cfg.auth_mode == AuthMode.ISOLATED_ANONYMOUS

    def test_authenticated_mode_opt_in(self):
        """Authenticated mode requires explicit opt-in."""
        cfg = SessionConfig(auth_mode=AuthMode.ISOLATED_AUTHENTICATED)
        assert cfg.auth_mode == AuthMode.ISOLATED_AUTHENTICATED

        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(
            execution_id="exec-auth",
            scenario_id="sc-auth",
            config=cfg,
        )
        assert session.auth_mode == AuthMode.ISOLATED_AUTHENTICATED

    def test_session_context_auth_mode_default(self):
        """SessionContext defaults to anonymous."""
        session = SessionContext()
        assert session.auth_mode == AuthMode.ISOLATED_ANONYMOUS


# ===========================================================================
# Test 20-21: Failure-Safe Teardown
# ===========================================================================

class TestFailureSafeTeardown:
    """Requirement 9: Context cleanup on every terminal outcome."""

    def test_teardown_on_page_close_error(self):
        """Teardown completes even if page.close() raises."""
        adapter, _ = _make_adapter_with_mock_browser()
        adapter.create_context(execution_id="exec-err", scenario_id="sc-err")
        adapter._page.close = MagicMock(side_effect=Exception("page crash"))

        result = adapter.close_context()

        # Should still attempt context close and report error
        assert result.success is False
        assert "page crash" in result.error
        assert adapter._page is None
        assert adapter._active_session is None

    def test_teardown_on_context_close_error(self):
        """Teardown completes even if context.close() raises."""
        adapter, _ = _make_adapter_with_mock_browser()
        adapter.create_context(execution_id="exec-err2", scenario_id="sc-err2")
        adapter._context.close = MagicMock(side_effect=Exception("context crash"))

        result = adapter.close_context()

        assert result.success is False
        assert "context crash" in result.error
        assert adapter._context is None

    def test_stop_calls_close_context_for_active_session(self):
        """stop() closes active session before closing browser."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-stop", scenario_id="sc-stop")

        adapter.stop()

        assert session.is_active is False
        assert adapter._active_session is None
        assert adapter._browser is None
        assert adapter._playwright is None

    def test_stop_without_active_session(self):
        """stop() works cleanly without an active session."""
        adapter, _ = _make_adapter_with_mock_browser()
        adapter._active_session = None

        # Should not raise
        adapter.stop()

        assert adapter._browser is None


# ===========================================================================
# Test 22-23: Parallel Scenario Safety
# ===========================================================================

class TestParallelScenarioSafety:
    """Requirement 10: No mutable module-level state, shared objects."""

    def test_separate_adapters_independent(self):
        """Two PlaywrightAdapter instances share no mutable state."""
        adapter_a = PlaywrightAdapter()
        adapter_b = PlaywrightAdapter()

        # Both start with None (no shared state) — that's correct isolation
        assert adapter_a._active_session is None
        assert adapter_b._active_session is None

        # Mutating instance state on one does not affect the other
        adapter_a._last_bot_message_count = 5
        assert adapter_b._last_bot_message_count == 0

        adapter_a._last_observed_text = "hello"
        assert adapter_b._last_observed_text == ""

    def test_session_context_no_shared_state(self):
        """SessionContext instances are fully independent."""
        s1 = SessionContext(execution_id="e1", scenario_id="s1")
        s2 = SessionContext(execution_id="e2", scenario_id="s2")

        s1.mark_closed()
        assert s2.is_active is True
        assert s1.is_active is False


# ===========================================================================
# Test 24-25: Evidence Isolation
# ===========================================================================

class TestEvidenceIsolation:
    """Requirement 11: Evidence tied to correct execution."""

    def test_session_context_carries_execution_id(self):
        """SessionContext carries execution_id for evidence linking."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-ev-001", scenario_id="sc-ev-001")

        assert session.execution_id == "exec-ev-001"
        assert session.scenario_id == "sc-ev-001"

    def test_teardown_result_traceable(self):
        """SessionTeardownResult is traceable to original session."""
        adapter, _ = _make_adapter_with_mock_browser()
        session = adapter.create_context(execution_id="exec-tr", scenario_id="sc-tr")

        result = adapter.close_context()

        assert result.session_id == session.session_id
        assert result.timestamp  # ISO timestamp present


# ===========================================================================
# Test 26-27: SessionConfig Options
# ===========================================================================

class TestSessionConfigOptions:
    """Requirement 8: Context creation API with configurable options."""

    def test_config_viewport_applied(self):
        """Viewport dimensions from SessionConfig are passed to new_context."""
        adapter, browser = _make_adapter_with_mock_browser()
        cfg = SessionConfig(viewport_width=1920, viewport_height=1080)

        adapter.create_context(config=cfg)

        # Find the call that created the scenario context (not the default from _make_adapter)
        calls = browser.new_context.call_args_list
        last_call = calls[-1]
        assert last_call.kwargs["viewport"] == {"width": 1920, "height": 1080}

    def test_config_locale_applied(self):
        """Locale from SessionConfig is passed to new_context."""
        adapter, browser = _make_adapter_with_mock_browser()
        cfg = SessionConfig(locale="fr-FR")

        adapter.create_context(config=cfg)

        calls = browser.new_context.call_args_list
        last_call = calls[-1]
        assert last_call.kwargs["locale"] == "fr-FR"

    def test_config_user_agent_applied(self):
        """User agent from SessionConfig is passed to new_context."""
        adapter, browser = _make_adapter_with_mock_browser()
        cfg = SessionConfig(user_agent="ChatQA-Bot/1.0")

        adapter.create_context(config=cfg)

        calls = browser.new_context.call_args_list
        last_call = calls[-1]
        assert last_call.kwargs["user_agent"] == "ChatQA-Bot/1.0"

    def test_default_config_no_extras(self):
        """Default SessionConfig doesn't add locale/timezone/user_agent."""
        adapter, browser = _make_adapter_with_mock_browser()

        adapter.create_context()

        calls = browser.new_context.call_args_list
        last_call = calls[-1]
        assert "locale" not in last_call.kwargs
        assert "timezone_id" not in last_call.kwargs
        assert "user_agent" not in last_call.kwargs


# ===========================================================================
# Test 28: No Domain-Specific Logic
# ===========================================================================

class TestNoDomainLeakage:
    """Requirement 12: Session isolation is generic, not tied to any domain."""

    def test_session_model_has_no_domain_terms(self):
        """Session domain model contains no domain-specific terms."""
        import inspect
        from backend.app.domain.models import session as session_module

        source = inspect.getsource(session_module)
        domain_terms = [
            "ecommerce", "banking", "healthcare", "insurance",
            "hotel", "airline", "restaurant", "retail",
            "checkout", "cart", "payment", "credit card",
        ]
        for term in domain_terms:
            assert term.lower() not in source.lower(), (
                f"Domain term '{term}' found in session isolation model"
            )

    def test_adapter_context_methods_no_domain_terms(self):
        """PlaywrightAdapter context methods contain no domain-specific terms."""
        import inspect
        from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter

        methods = ["create_context", "close_context"]
        for method_name in methods:
            method = getattr(PlaywrightAdapter, method_name)
            source = inspect.getsource(method)
            domain_terms = [
                "ecommerce", "banking", "healthcare",
                "hotel", "airline", "restaurant",
            ]
            for term in domain_terms:
                assert term.lower() not in source.lower(), (
                    f"Domain term '{term}' found in {method_name}"
                )


# ===========================================================================
# Test 29-30: Session Mark Closed / Lifecycle
# ===========================================================================

class TestSessionLifecycle:
    """Additional lifecycle tests for SessionContext."""

    def test_mark_closed_success(self):
        """mark_closed sets all fields correctly on success."""
        session = SessionContext(execution_id="e1", scenario_id="s1")
        assert session.is_active is True

        session.mark_closed(success=True)

        assert session.is_active is False
        assert session.cleanup_success is True
        assert session.cleanup_error is None
        assert session.closed_at is not None

    def test_mark_closed_with_error(self):
        """mark_closed records error information."""
        session = SessionContext(execution_id="e1", scenario_id="s1")
        session.mark_closed(success=False, error="cleanup failed")

        assert session.is_active is False
        assert session.cleanup_success is False
        assert session.cleanup_error == "cleanup failed"

    def test_adapter_start_resets_active_session(self):
        """start() resets any lingering active_session reference."""
        adapter = PlaywrightAdapter()
        adapter._active_session = SessionContext(execution_id="old")

        # Mock the start internals
        with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright") as mock_pw:
            mock_instance = MagicMock()
            mock_pw.return_value.start.return_value = mock_instance
            browser = MagicMock()
            mock_instance.chromium.launch.return_value = browser
            ctx = MagicMock()
            browser.new_context.return_value = ctx
            page = MagicMock()
            ctx.new_page.return_value = page

            adapter.start()

        assert adapter._active_session is None
