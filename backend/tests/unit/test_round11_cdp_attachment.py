"""
Round 11 Regression Suite — Safe CDP Browser Attachment.

Covers all 14 required Round 11 scenarios:
  1. Default isolated mode remains unchanged.
  2. CDP attachment connects via connect_over_cdp and reuses existing context and non-blank page.
  3. CDP attachment prefers an existing application/chatbot page over about:blank.
  4. CDP attachment fails cleanly when no usable page exists (never falls back to launching).
  5. CDP attachment fails cleanly when connect_over_cdp fails (never falls back to launching).
  6. CDP close_context() does not close external page or context.
  7. CDP stop() disconnects Playwright without closing Chrome, context, or tabs (idempotent).
  8. CDP startup does not navigate away from the user's open page or run login automation.
  9. CDP mode skips probe_in_disposable_context() and never falsely classifies an unverified failure
     as REPRODUCIBLE_ERROR_ON_VALID_INPUT.
 10. CDP mode skips clean-context session replay and never replays prior messages into a new context.
 11. Popup/new-tab handler switches to a relevant newly opened chat page and keeps old pages open.
 12. Popup/new-tab handler ignores blank or unrelated pages.
 13. Session-expiry guard stops as BLOCKED with SESSION_EXPIRED_OR_CHAT_LOST after an earlier
     successful exchange and does not create a target defect.
 14. Pause, resume, and stop primitives preserve the external browser session.

Zero external Gemini API calls. Uses MockProvider, local fixtures, and deterministic fakes/mocks.
"""
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import StopCondition
from backend.app.domain.models.conversation import BotObservation
from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.session import (
    AuthMode,
    BrowserMode,
    SessionConfig,
    sanitize_cdp_endpoint_url,
    validate_cdp_endpoint_url,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ---------------------------------------------------------------------------
# Helpers & Deterministic Fakes
# ---------------------------------------------------------------------------

def _make_fake_page(
    url: str = "https://qa-app.example.test/chat",
    has_chat_signals: bool = True,
    is_closed: bool = False,
) -> MagicMock:
    page = MagicMock(name=f"FakePage<{url}>")
    page.url = url
    page.is_closed.return_value = is_closed
    page._listeners: Dict[str, List[Callable]] = {}

    def _on(event_name: str, cb: Callable) -> None:
        page._listeners.setdefault(event_name, []).append(cb)

    page.on.side_effect = _on
    if has_chat_signals:
        page.query_selector.return_value = MagicMock(name="ChatInputElement")
    else:
        page.query_selector.return_value = None
    page.screenshot.return_value = b"\x89PNG\r\n\x1a\nfake"
    page.content.return_value = "<html><body><div id='chat'>Chat Ready</div></body></html>"
    return page


def _make_fake_context(pages: Optional[List[MagicMock]] = None) -> MagicMock:
    ctx = MagicMock(name="FakeBrowserContext")
    ctx.pages = list(pages or [])
    ctx._listeners: Dict[str, List[Callable]] = {}

    def _on(event_name: str, cb: Callable) -> None:
        ctx._listeners.setdefault(event_name, []).append(cb)

    def _emit(event_name: str, *args: Any) -> None:
        for cb in list(ctx._listeners.get(event_name, [])):
            cb(*args)

    ctx.on.side_effect = _on
    ctx.emit = _emit
    return ctx


def _make_scenario(
    scenario_id: str = "scen-r11",
    browser_mode: str = "ISOLATED",
    cdp_url: Optional[str] = None,
    auth_mode: str = "ISOLATED_ANONYMOUS",
    credential_profile: Optional[str] = None,
    max_actions: int = 10,
) -> QAScenario:
    return QAScenario(
        id=scenario_id,
        requirement_id="REQ-R11",
        objective="Verify chatbot workflow in Round 11",
        expected_behavior="Chatbot responds accurately to user requests.",
        persona=Persona(
            id="persona-r11",
            name="QA Tester",
            tone="polite",
            behavioral_traits=["clear"],
            known_facts={"full_name": "Alex Morgan", "day": "Monday"},
        ),
        goal="Complete a greeting and name exchange with the chatbot.",
        requirements_text=["The chatbot must greet the user and accept their full name."],
        test_data={"full_name": "Alex Morgan", "day": "Monday"},
        knowledge={"full_name": "Alex Morgan", "day": "Monday"},
        browser_mode=browser_mode,
        cdp_url=cdp_url,
        auth_mode=auth_mode,
        credential_profile=credential_profile,
        max_actions=max_actions,
    )


def _chat_page_state(url: str = "https://qa-app.example.test/chat") -> PageState:
    return PageState(
        url=url,
        title="Authorized QA Chat",
        inferred_screen_type="CHAT_OPEN",
        visible_text_summary="Welcome! How can I help you today?",
        interactive_elements=[
            UIElementCandidate(
                id="el-chat-input",
                tag_name="textarea",
                role="textbox",
                text="",
                placeholder="Type your message...",
                accessible_name="Chat message input",
                selector_hint="#chat-input",
                is_visible=True,
                is_enabled=True,
            ),
            UIElementCandidate(
                id="el-send-btn",
                tag_name="button",
                role="button",
                text="Send",
                accessible_name="Send",
                selector_hint="#send-btn",
                is_visible=True,
                is_enabled=True,
            ),
        ],
    )


def _login_page_state(url: str = "https://qa-app.example.test/login") -> PageState:
    return PageState(
        url=url,
        title="Sign In — Session Expired",
        inferred_screen_type="LOGIN",
        visible_text_summary="Your session has expired. Please log in again.",
        interactive_elements=[
            UIElementCandidate(
                id="el-username",
                tag_name="input",
                role="textbox",
                input_type="text",
                placeholder="Username",
                accessible_name="Username",
                selector_hint="#username",
                is_visible=True,
                is_enabled=True,
            ),
            UIElementCandidate(
                id="el-password",
                tag_name="input",
                role="textbox",
                input_type="password",
                placeholder="Password",
                accessible_name="Password",
                selector_hint="#password",
                is_visible=True,
                is_enabled=True,
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Session Configuration & Validation Tests (Item A)
# ---------------------------------------------------------------------------

class TestSessionConfigBrowserMode:
    def test_session_config_defaults_to_isolated(self):
        cfg = SessionConfig()
        assert cfg.browser_mode == BrowserMode.ISOLATED
        assert cfg.cdp_url is None
        assert cfg.auth_mode == AuthMode.ISOLATED_ANONYMOUS

    def test_session_config_cdp_attached_requires_valid_cdp_url(self):
        with pytest.raises(ValueError, match="BrowserMode.CDP_ATTACHED requires a non-empty cdp_url"):
            SessionConfig(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url=None)

        with pytest.raises(ValueError, match="Invalid cdp_url scheme"):
            SessionConfig(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="ftp://127.0.0.1:9222")

        cfg = SessionConfig(
            browser_mode=BrowserMode.CDP_ATTACHED,
            cdp_url="http://127.0.0.1:9222",
        )
        assert cfg.browser_mode == BrowserMode.CDP_ATTACHED
        assert cfg.cdp_url == "http://127.0.0.1:9222"

    def test_cdp_url_sanitization_redacts_credentials_and_tokens(self):
        raw = "ws://user:supersecret@127.0.0.1:9222/devtools/browser/9f8e7d6c-secret-guid?token=abcd1234"
        sanitized = sanitize_cdp_endpoint_url(raw)
        assert "supersecret" not in sanitized
        assert "abcd1234" not in sanitized
        assert "9f8e7d6c-secret-guid" not in sanitized
        assert "127.0.0.1:9222" in sanitized
        assert "/devtools/<redacted>" in sanitized


# ---------------------------------------------------------------------------
# Test 1: Default isolated mode remains unchanged
# ---------------------------------------------------------------------------

def test_01_default_isolated_mode_remains_unchanged():
    adapter = PlaywrightAdapter()
    assert adapter.browser_mode == BrowserMode.ISOLATED
    assert adapter.is_cdp_attached is False
    assert adapter._owns_browser is True
    assert adapter._owns_context is True
    assert adapter._owns_page is True

    mock_pw_cm = MagicMock()
    mock_pw = MagicMock()
    mock_browser = MagicMock()
    mock_init_ctx = MagicMock()
    mock_init_page = _make_fake_page("about:blank", has_chat_signals=False)
    mock_scen_ctx = MagicMock()
    mock_scen_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)

    mock_pw_cm.start.return_value = mock_pw
    mock_pw.chromium.launch.return_value = mock_browser
    mock_browser.new_context.side_effect = [mock_init_ctx, mock_scen_ctx]
    mock_init_ctx.new_page.return_value = mock_init_page
    mock_scen_ctx.new_page.return_value = mock_scen_page

    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(headless=True)
        assert adapter.is_cdp_attached is False
        assert adapter._owns_browser is True
        mock_pw.chromium.launch.assert_called_once_with(headless=True)
        mock_pw.chromium.connect_over_cdp.assert_not_called()

        session = adapter.create_context(execution_id="exec-iso-1", scenario_id="scen-1")
        assert session.browser_mode == BrowserMode.ISOLATED
        assert session.is_active is True
        mock_init_page.close.assert_called_once()
        mock_init_ctx.close.assert_called_once()

        teardown = adapter.close_context()
        assert teardown.success is True
        assert teardown.cookies_cleared is True
        assert teardown.storage_cleared is True
        assert teardown.external_browser_preserved is False
        mock_scen_page.close.assert_called_once()
        mock_scen_ctx.close.assert_called_once()

        adapter.stop()
        mock_browser.close.assert_called_once()
        mock_pw.stop.assert_called_once()


# ---------------------------------------------------------------------------
# Test 2: CDP attachment connects via connect_over_cdp and reuses existing context & page
# ---------------------------------------------------------------------------

def test_02_cdp_attachment_connects_and_reuses_existing_context_and_page():
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(
            headless=False,
            browser_mode=BrowserMode.CDP_ATTACHED,
            cdp_url="http://127.0.0.1:9222",
        )

        mock_pw.chromium.connect_over_cdp.assert_called_once_with("http://127.0.0.1:9222")
        mock_pw.chromium.launch.assert_not_called()
        mock_browser.new_context.assert_not_called()
        existing_ctx.new_page.assert_not_called()

        assert adapter.is_cdp_attached is True
        assert adapter._owns_browser is False
        assert adapter._owns_context is False
        assert adapter._owns_page is False
        assert adapter._context is existing_ctx
        assert adapter.page is existing_page

        # create_context in CDP mode must also reuse the existing context and page
        session = adapter.create_context(
            execution_id="exec-cdp-1",
            scenario_id="scen-cdp-1",
            config=SessionConfig(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222"),
        )
        assert session.browser_mode == BrowserMode.CDP_ATTACHED
        assert adapter._context is existing_ctx
        assert adapter.page is existing_page
        mock_browser.new_context.assert_not_called()
        existing_ctx.new_page.assert_not_called()


# ---------------------------------------------------------------------------
# Test 3: CDP attachment prefers an existing application/chatbot page over about:blank
# ---------------------------------------------------------------------------

def test_03_cdp_attachment_prefers_application_chatbot_page_over_about_blank():
    blank_page = _make_fake_page("about:blank", has_chat_signals=False)
    devtools_page = _make_fake_page("devtools://devtools/bundled/inspector.html", has_chat_signals=False)
    portal_page = _make_fake_page("https://portal.example.test/dashboard", has_chat_signals=False)
    chat_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)

    ctx_1 = _make_fake_context(pages=[blank_page, devtools_page])
    ctx_2 = _make_fake_context(pages=[portal_page, chat_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [ctx_1, ctx_2]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(
            browser_mode=BrowserMode.CDP_ATTACHED,
            cdp_url="http://127.0.0.1:9222",
            preferred_url="https://qa-app.example.test/chat",
        )
        assert adapter._context is ctx_2
        assert adapter.page is chat_page


# ---------------------------------------------------------------------------
# Test 4: CDP attachment fails cleanly when no usable page exists
# ---------------------------------------------------------------------------

def test_04_cdp_attachment_fails_cleanly_when_no_usable_page_exists():
    blank_page = _make_fake_page("about:blank", has_chat_signals=False)
    chrome_internal_page = _make_fake_page("chrome://newtab/", has_chat_signals=False)
    ctx = _make_fake_context(pages=[blank_page, chrome_internal_page])

    mock_browser = MagicMock()
    mock_browser.contexts = [ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        with pytest.raises(RuntimeError, match="No usable non-blank application page found"):
            adapter.start(
                browser_mode=BrowserMode.CDP_ATTACHED,
                cdp_url="http://127.0.0.1:9222",
            )
        # Never falls back to launching a new browser or creating a page
        mock_pw.chromium.launch.assert_not_called()
        mock_browser.new_context.assert_not_called()
        ctx.new_page.assert_not_called()
        # Never closes user's browser or pages on failure, but stops Playwright client
        blank_page.close.assert_not_called()
        ctx.close.assert_not_called()
        mock_browser.close.assert_not_called()
        mock_pw.stop.assert_called_once()


# ---------------------------------------------------------------------------
# Test 5: CDP attachment fails cleanly when connect_over_cdp fails
# ---------------------------------------------------------------------------

def test_05_cdp_attachment_fails_cleanly_when_connect_over_cdp_fails():
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.side_effect = Exception("ECONNREFUSED 127.0.0.1:9222")
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        with pytest.raises(RuntimeError, match="CDP browser attachment failed"):
            adapter.start(
                browser_mode=BrowserMode.CDP_ATTACHED,
                cdp_url="http://127.0.0.1:9222",
            )
        # Mandatory constraint 6: Never silently fall back to launching a new browser
        mock_pw.chromium.launch.assert_not_called()
        mock_pw.stop.assert_called_once()


# ---------------------------------------------------------------------------
# Test 6: CDP close_context() does not close external page or context
# ---------------------------------------------------------------------------

def test_06_cdp_close_context_does_not_close_external_page_or_context():
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222")
        session = adapter.create_context(
            execution_id="exec-cdp-close",
            scenario_id="scen-cdp-close",
            config=SessionConfig(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222"),
        )
        res = adapter.close_context()
        assert res.success is True
        assert res.cookies_cleared is False
        assert res.storage_cleared is False
        assert res.service_workers_cleared is False
        assert res.external_browser_preserved is True
        assert session.is_active is False

        # External page, context, and browser must NEVER be closed
        existing_page.close.assert_not_called()
        existing_ctx.close.assert_not_called()
        mock_browser.close.assert_not_called()

        # Calling close_context() a second time is safe and idempotent
        res2 = adapter.close_context()
        assert res2.success is True
        existing_page.close.assert_not_called()
        existing_ctx.close.assert_not_called()


# ---------------------------------------------------------------------------
# Test 7: CDP stop() disconnects Playwright without closing Chrome, context, or tabs
# ---------------------------------------------------------------------------

def test_07_cdp_stop_disconnects_without_closing_chrome_context_or_tabs():
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222")
        adapter.create_context(
            execution_id="exec-cdp-stop",
            scenario_id="scen-cdp-stop",
            config=SessionConfig(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222"),
        )

        # Call stop() multiple times to verify idempotency
        adapter.stop()
        adapter.stop()

        existing_page.close.assert_not_called()
        existing_ctx.close.assert_not_called()
        mock_browser.close.assert_not_called()
        mock_pw.stop.assert_called_once()
        assert adapter._page is None
        assert adapter._context is None
        assert adapter._browser is None
        assert adapter._playwright is None


# ---------------------------------------------------------------------------
# Test 8: CDP startup does not navigate away from user's open page or run login automation
# ---------------------------------------------------------------------------

def test_08_cdp_startup_does_not_navigate_or_run_login_automation(tmp_path: Path):
    existing_page = _make_fake_page("https://qa-app.example.test/authenticated-chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    adapter.navigate = MagicMock(side_effect=AssertionError("navigate() must NOT be called in CDP_ATTACHED startup!"))
    adapter.authenticate_form = MagicMock(
        side_effect=AssertionError("authenticate_form() must NOT be called in CDP_ATTACHED startup!")
    )
    adapter.send_message = MagicMock()
    adapter.observe_response = MagicMock(
        side_effect=[
            BotObservation(text="Hello! What is your full name?", response_complete=True),
            BotObservation(text="Thank you, Alex Morgan. Your session is complete.", response_complete=True),
        ]
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state("https://qa-app.example.test/authenticated-chat")

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Provide full name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "control_finish_pass",
                "verdict": "PASS",
                "reasoning": "Chatbot accepted name and completed.",
                "confidence": 0.95,
                "audits": [
                    {
                        "requirement_id": "REQ-1",
                        "status": "SATISFIED",
                        "evidence_turn_ids": [1, 2],
                        "reason": "Greeted and accepted full name",
                    }
                ],
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(
        scenario_id="scen-r11-cdp-startup",
        browser_mode="CDP_ATTACHED",
        cdp_url="http://127.0.0.1:9222",
        auth_mode="ISOLATED_AUTHENTICATED",  # Even if set, CDP mode must NOT run login automation
        credential_profile=None,
    )

    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(
            scenario=scenario,
            target_url="https://qa-app.example.test/landing",
            headless=False,
        )

    assert result.stop_condition == StopCondition.PASS
    adapter.navigate.assert_not_called()
    adapter.authenticate_form.assert_not_called()
    existing_page.close.assert_not_called()
    existing_ctx.close.assert_not_called()
    mock_browser.close.assert_not_called()
    assert any("CDP_ATTACHED:" in n for n in result.evidence_notes)


# ---------------------------------------------------------------------------
# Test 9: CDP mode skips probe_in_disposable_context() and never falsely classifies
#         an unverified failure as REPRODUCIBLE_ERROR_ON_VALID_INPUT
# ---------------------------------------------------------------------------

def test_09_cdp_mode_skips_disposable_probe_and_recovers_on_active_session(tmp_path: Path):
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock()
    # Attempt 1 -> error, Attempt 2 -> error, Attempt 3 (on preserved active session) -> succeeds!
    adapter.observe_response = MagicMock(
        side_effect=[
            BotObservation(text="Hello! What is your full name?", response_complete=True),
            BotObservation(text="Something went wrong. Please try again.", response_complete=True),
            BotObservation(text="Something went wrong. Please try again.", response_complete=True),
            BotObservation(text="Thank you, Alex Morgan!", response_complete=True),
        ]
    )
    probe_spy = MagicMock(wraps=adapter.probe_in_disposable_context)
    adapter.probe_in_disposable_context = probe_spy

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Send full name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "control_finish_pass",
                "verdict": "PASS",
                "reasoning": "Recovered on active session.",
                "confidence": 0.95,
                "audits": [
                    {
                        "requirement_id": "REQ-1",
                        "status": "SATISFIED",
                        "evidence_turn_ids": [1, 6],
                        "reason": "Accepted after retry",
                    }
                ],
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(
        scenario_id="scen-r11-skip-probe",
        browser_mode="CDP_ATTACHED",
        cdp_url="http://127.0.0.1:9222",
    )

    with patch.dict("os.environ", {"TRANSIENT_RETRY_DELAY_SECONDS": "0.0"}):
        with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
            result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    # Probe was never called, no disposable context was created, and no false REPRODUCIBLE_ERROR_ON_VALID_INPUT defect!
    probe_spy.assert_not_called()
    mock_browser.new_context.assert_not_called()
    assert any("ATTACHED_SESSION_PROBE_SKIPPED" in n for n in result.evidence_notes)
    assert not any(
        getattr(d, "classification", None) == "REPRODUCIBLE_ERROR_ON_VALID_INPUT" for d in (result.defects or [])
    )
    assert result.stop_condition == StopCondition.PASS


# ---------------------------------------------------------------------------
# Test 10: CDP mode skips clean-context session replay and never replays prior messages
# ---------------------------------------------------------------------------

def test_10_cdp_mode_skips_clean_context_session_replay(tmp_path: Path):
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    sent_messages: List[str] = []
    adapter.send_message = MagicMock(side_effect=lambda message, **kw: sent_messages.append(message))
    # Initial greeting -> Step 1 ("Hello") succeeds -> Step 2 ("Alex Morgan") fails on attempts 1, 2, and 3
    adapter.observe_response = MagicMock(
        side_effect=[
            BotObservation(text="Welcome! Say hello to begin.", response_complete=True),
            BotObservation(text="Hi! What is your full name?", response_complete=True),
            BotObservation(text="Something went wrong. Please try again.", response_complete=True),
            BotObservation(text="Something went wrong. Please try again.", response_complete=True),
            BotObservation(text="Something went wrong. Please try again.", response_complete=True),
        ]
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Hello",
                "reasoning": "Greet bot",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "greeting",
                    "dialogue_state": "GREETING",
                    "intent": "greet_chatbot",
                    "question_type": "open_greeting",
                    "requested_fact_key": None,
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Send full name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(
        scenario_id="scen-r11-skip-replay",
        browser_mode="CDP_ATTACHED",
        cdp_url="http://127.0.0.1:9222",
    )

    with patch.dict("os.environ", {"TRANSIENT_RETRY_DELAY_SECONDS": "0.0"}):
        with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
            result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    # Prior turn "Hello" was sent ONCE (in step 1) and NEVER replayed!
    assert sent_messages.count("Hello") == 1
    # "Alex Morgan" was tried at most 3 times on the active session (attempts 1, 2, 3), never a 4th replay attempt
    assert sent_messages.count("Alex Morgan") == 3
    mock_browser.new_context.assert_not_called()
    assert any("ATTACHED_SESSION_PROBE_SKIPPED" in n for n in result.evidence_notes)
    assert any("ATTACHED_SESSION_REPLAY_SKIPPED" in n for n in result.evidence_notes)
    assert result.stop_condition == StopCondition.CHATBOT_RUNTIME_ERROR
    existing_page.close.assert_not_called()
    existing_ctx.close.assert_not_called()


# ---------------------------------------------------------------------------
# Test 11: Popup/new-tab handler switches to a relevant newly opened chat page
#          and keeps old pages open
# ---------------------------------------------------------------------------

def test_11_popup_handler_switches_to_relevant_chat_page_and_keeps_old_page_open():
    launcher_page = _make_fake_page("https://qa-app.example.test/portal", has_chat_signals=False)
    popup_chat_page = _make_fake_page("https://qa-app.example.test/chat-window", has_chat_signals=True)
    ctx = _make_fake_context(pages=[launcher_page])

    mock_browser = MagicMock()
    mock_browser.contexts = [ctx]
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222")
        assert adapter.page is launcher_page

        # Simulate stale frame/observation state before popup opens
        adapter._chat_frame = MagicMock(name="OldFrame")
        adapter._last_bot_message_count = 5
        adapter._last_observed_text = "Old text"

        # Emit "page" event on context for the newly opened chat tab
        ctx.pages.append(popup_chat_page)
        ctx.emit("page", popup_chat_page)

        assert adapter.page is popup_chat_page
        assert adapter._owns_page is False
        assert adapter._chat_frame is None
        assert adapter._last_bot_message_count == 0
        assert adapter._last_observed_text == ""
        assert len(adapter._popup_switch_events) == 1
        assert adapter._popup_switch_events[0]["new_url"] == "https://qa-app.example.test/chat-window"

        # Original launcher page and new popup page must both remain open
        launcher_page.close.assert_not_called()
        popup_chat_page.close.assert_not_called()


# ---------------------------------------------------------------------------
# Test 12: Popup/new-tab handler ignores blank or unrelated pages
# ---------------------------------------------------------------------------

def test_12_popup_handler_ignores_blank_or_unrelated_pages():
    active_chat_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    blank_popup = _make_fake_page("about:blank", has_chat_signals=False)
    devtools_popup = _make_fake_page("devtools://devtools/bundled/inspector.html", has_chat_signals=False)
    unrelated_popup = _make_fake_page("https://external-ads.example.org/banner", has_chat_signals=False)

    ctx = _make_fake_context(pages=[active_chat_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [ctx]
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222")
        assert adapter.page is active_chat_page

        ctx.emit("page", blank_popup)
        assert adapter.page is active_chat_page

        ctx.emit("page", devtools_popup)
        assert adapter.page is active_chat_page

        ctx.emit("page", unrelated_popup)
        assert adapter.page is active_chat_page
        assert len(adapter._popup_switch_events) == 0


# ---------------------------------------------------------------------------
# Test 13: Session-expiry guard stops as BLOCKED with SESSION_EXPIRED_OR_CHAT_LOST
#          and does not create a target defect
# ---------------------------------------------------------------------------

def test_13_session_expiry_guard_stops_as_blocked_without_target_defect(tmp_path: Path):
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock()
    adapter.observe_response = MagicMock(
        side_effect=[
            BotObservation(text="Welcome! Please tell me your full name.", response_complete=True),
            BotObservation(text="Got it, Alex Morgan! What day would you like?", response_complete=True),
        ]
    )

    # Step 1 observes CHAT_OPEN; Step 2 observes that session expired and redirected to LOGIN screen
    observer = MagicMock(spec=PageObserver)
    observer.observe.side_effect = [
        _chat_page_state("https://qa-app.example.test/chat"),
        _login_page_state("https://qa-app.example.test/login"),
    ]

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Provide full name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Provide day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(
        scenario_id="scen-r11-session-expiry",
        browser_mode="CDP_ATTACHED",
        cdp_url="http://127.0.0.1:9222",
    )

    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "SESSION_EXPIRED_OR_CHAT_LOST" in result.stop_reason
    # Only the first message ("Alex Morgan") was sent; stopped before submitting "Monday" into expired session
    assert adapter.send_message.call_count == 1
    # Mandatory constraint: Do NOT report session expiry as a chatbot defect
    assert result.defect is None
    assert result.defects == []
    # Evidence captured and external browser preserved
    assert len(result.screenshot_paths) >= 1
    existing_page.close.assert_not_called()
    existing_ctx.close.assert_not_called()
    mock_browser.close.assert_not_called()


def test_13b_session_expiry_guard_stops_when_chat_input_disappears_mid_run(tmp_path: Path):
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    send_calls = []

    def _send_side_effect(message: str, **kwargs: Any) -> None:
        send_calls.append(message)
        if len(send_calls) >= 2:
            # Simulate chat widget disappearing from DOM mid-conversation
            existing_page.query_selector.return_value = None
            raise RuntimeError("Chatbot input element could not be resolved.")

    adapter.send_message = MagicMock(side_effect=_send_side_effect)
    adapter._discover_input_in_dom = MagicMock(return_value=None)
    adapter.observe_response = MagicMock(
        side_effect=[
            BotObservation(text="Welcome! Please tell me your full name.", response_complete=True),
            BotObservation(text="Got it, Alex Morgan! What day would you like?", response_complete=True),
        ]
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state("https://qa-app.example.test/chat")

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Provide full name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Provide day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(
        scenario_id="scen-r11-chat-lost",
        browser_mode="CDP_ATTACHED",
        cdp_url="http://127.0.0.1:9222",
    )

    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "SESSION_EXPIRED_OR_CHAT_LOST" in result.stop_reason
    # Stopped immediately on the input-missing failure without retrying 4 times
    assert len(send_calls) == 2
    assert result.defect is None
    assert result.defects == []
    existing_page.close.assert_not_called()
    existing_ctx.close.assert_not_called()


# ---------------------------------------------------------------------------
# Test 14: Pause, resume, and stop primitives preserve the external browser session
# ---------------------------------------------------------------------------

def test_14_pause_resume_and_stop_primitives_preserve_external_browser_session(tmp_path: Path):
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    existing_ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock()
    mock_browser.contexts = [existing_ctx]

    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock()
    mock_pw_cm.start.return_value = mock_pw

    adapter = PlaywrightAdapter()
    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Provide name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Provide day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    # Verify pause() and resume() state transitions
    assert agent.is_paused is False
    agent.pause()
    assert agent.is_paused is True
    assert adapter.is_paused is True

    # Spawn a short background thread that resumes and then requests stop after step 1
    def _send_and_trigger_pause_stop(message: str, **kwargs: Any) -> None:
        # After first message is sent, pause briefly, resume, then request stop before step 2 sends
        agent.pause()
        assert agent.is_paused is True

        def _delayed_resume_and_stop() -> None:
            time.sleep(0.08)
            agent.resume()
            assert agent.is_paused is False
            agent.request_stop()
            assert agent.is_stop_requested is True

        t = threading.Thread(target=_delayed_resume_and_stop, daemon=True)
        t.start()

    adapter.send_message = MagicMock(side_effect=_send_and_trigger_pause_stop)
    adapter.observe_response = MagicMock(
        return_value=BotObservation(text="Hello! What is your full name?", response_complete=True)
    )

    scenario = _make_scenario(
        scenario_id="scen-r11-lifecycle",
        browser_mode="CDP_ATTACHED",
        cdp_url="http://127.0.0.1:9222",
    )

    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "EXECUTION_STOPPED_BY_USER" in result.stop_reason
    # Step 2 message ("Monday") was never sent because stop was requested
    assert adapter.send_message.call_count == 1
    # No target defect created for user-requested stop
    assert result.defects == []
    # External browser, context, and page were preserved without closing
    existing_page.close.assert_not_called()
    existing_ctx.close.assert_not_called()
    mock_browser.close.assert_not_called()
    mock_pw.stop.assert_called_once()


# ===========================================================================

# ===========================================================================
# Targeted Corrections — Section A: Fix CDP startup fallback
# ===========================================================================

def test_item_a_cdp_startup_failure_does_not_invoke_isolated_browser_or_navigate(tmp_path: Path):
    """
    CDP startup failure must record TARGET_UNREACHABLE with a clear CDP attachment error
    and MUST NEVER silently fall back to launching an isolated browser or navigating.
    """
    adapter = PlaywrightAdapter()
    adapter.start = MagicMock(side_effect=RuntimeError("CDP connection to 127.0.0.1:9222 refused"))
    adapter.navigate = MagicMock(side_effect=AssertionError("navigate() must NEVER be called if CDP startup fails!"))
    adapter.create_context = MagicMock()

    observer = MagicMock(spec=PageObserver)
    provider = MockProvider(canned_actions=[])
    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(
        scenario_id="scen-cdp-fail-no-fallback",
        browser_mode="CDP_ATTACHED",
        cdp_url="http://127.0.0.1:9222",
    )

    result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.TARGET_UNREACHABLE
    assert "CDP browser attachment failed" in result.stop_reason
    assert "127.0.0.1:9222" in result.stop_reason
    # Proves isolated browser startup was never attempted
    adapter.navigate.assert_not_called()
    adapter.create_context.assert_not_called()
    assert adapter.start.call_count == 1
    assert adapter.start.call_args[1]["browser_mode"] == BrowserMode.CDP_ATTACHED


# ===========================================================================
# Targeted Corrections — Section B: Pause / Resume / Stop / Budget
# ===========================================================================

def test_item_b1_pause_before_sending_message(tmp_path: Path):
    """
    Pausing the agent before a message is sent halts execution until resumed.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    send_times: List[float] = []

    def _track_send(message: str, **kwargs: Any) -> None:
        send_times.append(time.time())

    adapter.send_message = MagicMock(side_effect=_track_send)
    adapter.observe_response = MagicMock(
        return_value=BotObservation(text="Hello Alex Morgan!", response_complete=True)
    )

    pause_start = 0.0

    def _observe_and_pause(*args: Any, **kwargs: Any) -> PageState:
        nonlocal pause_start
        if not agent.is_paused and not send_times:
            agent.pause()
            pause_start = time.time()
            threading.Thread(target=_delayed_resume, daemon=True).start()
        return _chat_page_state()

    def _delayed_resume() -> None:
        time.sleep(0.08)
        agent.resume()

    observer = MagicMock(spec=PageObserver)
    observer.observe.side_effect = _observe_and_pause

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Send name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "control_finish_pass",
                "verdict": "PASS",
                "reasoning": "Done",
                "confidence": 0.95,
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-b1", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.PASS
    assert len(send_times) == 1
    # Confirms message was sent only AFTER the delayed resume
    assert send_times[0] - pause_start >= 0.06


def test_item_b2_resume_after_pause_preserves_session(tmp_path: Path):
    """
    Resuming after pause preserves the active browser context and conversation history.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock()
    adapter.observe_response = MagicMock(
        side_effect=[
            BotObservation(text="Hello! Name?", response_complete=True),
            BotObservation(text="Got it, Alex Morgan. Day?", response_complete=True),
        ]
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
            {
                "action": "control_finish_pass",
                "verdict": "PASS",
                "reasoning": "Done",
                "confidence": 0.95,
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    # Pause after step 1 executes, then resume in background thread
    def _on_step1_send(message: str, **kwargs: Any) -> None:
        agent.pause()

        def _do_resume() -> None:
            time.sleep(0.04)
            agent.resume()

        threading.Thread(target=_do_resume, daemon=True).start()

    adapter.send_message.side_effect = _on_step1_send

    scenario = _make_scenario(scenario_id="scen-b2", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.PASS
    # Both messages were sent and context was preserved without recreating
    assert adapter.send_message.call_count == 2
    mock_browser.new_context.assert_not_called()


def test_item_b3_stop_while_paused_exits_promptly(tmp_path: Path):
    """
    Requesting stop while paused immediately breaks the wait loop with EXECUTION_STOPPED_BY_USER.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock()

    def _observe_and_pause(*args: Any, **kwargs: Any) -> PageState:
        if not agent.is_paused:
            agent.pause()

            def _stop_after_delay() -> None:
                time.sleep(0.04)
                agent.request_stop()

            threading.Thread(target=_stop_after_delay, daemon=True).start()
        return _chat_page_state()

    observer = MagicMock(spec=PageObserver)
    observer.observe.side_effect = _observe_and_pause

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            }
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    start_t = time.time()
    scenario = _make_scenario(scenario_id="scen-b3", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    elapsed = time.time() - start_t
    assert result.stop_condition == StopCondition.BLOCKED
    assert "EXECUTION_STOPPED_BY_USER" in result.stop_reason
    assert adapter.send_message.call_count == 0
    assert elapsed < 1.0  # Exited promptly


def test_item_b4_stop_between_messages(tmp_path: Path):
    """
    Requesting stop between messages cleanly finishes step 1 and halts before step 2.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()

    def _send_step1(*args: Any, **kwargs: Any) -> None:
        # Request stop right after step 1 send finishes
        agent.request_stop()

    adapter.send_message = MagicMock(side_effect=_send_step1)
    adapter.observe_response = MagicMock(
        return_value=BotObservation(text="Hello Alex Morgan! Name accepted.", response_complete=True)
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-b4", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "EXECUTION_STOPPED_BY_USER" in result.stop_reason
    assert adapter.send_message.call_count == 1  # Step 2 was never sent


def test_item_b5_budget_exhaustion_while_paused_reports_budget_exceeded(tmp_path: Path):
    """
    If scenario budget expires while paused, the agent must report SCENARIO_BUDGET_EXCEEDED
    (NOT EXECUTION_STOPPED_BY_USER).
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()

    def _observe_and_pause(*args: Any, **kwargs: Any) -> PageState:
        if not agent.is_paused:
            agent.pause()

            def _expire_budget_after_delay() -> None:
                time.sleep(0.04)
                agent.budget_tracker.scenario_deadline = time.time() - 10.0

            threading.Thread(target=_expire_budget_after_delay, daemon=True).start()
        return _chat_page_state()

    observer = MagicMock(spec=PageObserver)
    observer.observe.side_effect = _observe_and_pause

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            }
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-b5", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "SCENARIO_BUDGET_EXCEEDED" in result.stop_reason
    assert "EXECUTION_STOPPED_BY_USER" not in result.stop_reason


def test_item_b6_no_additional_message_sent_after_stop_request(tmp_path: Path):
    """
    Once stop is requested, no further actions or messages are sent to the target.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock()

    def _observe_and_stop(*args: Any, **kwargs: Any) -> PageState:
        agent.request_stop()
        return _chat_page_state()

    observer = MagicMock(spec=PageObserver)
    observer.observe.side_effect = _observe_and_stop

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            }
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-b6", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "EXECUTION_STOPPED_BY_USER" in result.stop_reason
    assert adapter.send_message.call_count == 0


# ===========================================================================
# Targeted Corrections — Section C: Session-Expiry vs Infrastructure Errors
# ===========================================================================

def test_item_c1_session_expiry_login_redirect(tmp_path: Path):
    """
    After an earlier successful exchange, page transitioning to login screen reports
    SESSION_EXPIRED_OR_CHAT_LOST (BLOCKED) with no defect.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock()
    adapter.observe_response = MagicMock(
        return_value=BotObservation(text="Hello Alex Morgan!", response_complete=True)
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.side_effect = [
        _chat_page_state("https://qa-app.example.test/chat"),
        _login_page_state("https://qa-app.example.test/login"),
    ]

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-c1", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "SESSION_EXPIRED_OR_CHAT_LOST" in result.stop_reason
    assert "login screen" in result.stop_reason
    assert result.defects == []


def test_item_c2_session_expiry_missing_chat_input(tmp_path: Path):
    """
    After an earlier successful exchange, chat input disappearing and unable to recover
    reports SESSION_EXPIRED_OR_CHAT_LOST (BLOCKED) with no defect.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock(
        side_effect=[
            None,
            RuntimeError("Chatbot input element could not be resolved in active DOM"),
        ]
    )
    adapter.observe_response = MagicMock(
        return_value=BotObservation(text="Hello Alex Morgan!", response_complete=True)
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state("https://qa-app.example.test/chat")

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-c2", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BLOCKED
    assert "SESSION_EXPIRED_OR_CHAT_LOST" in result.stop_reason
    assert result.defects == []


def test_item_c3_closed_tab_reports_browser_automation_error_not_session_expiry(tmp_path: Path):
    """
    If the tab is closed ('target closed' / 'page has been closed'), it must be classified
    as BROWSER_AUTOMATION_ERROR, NOT SESSION_EXPIRED_OR_CHAT_LOST and no target defect.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock(
        side_effect=[
            None,
            RuntimeError("Target page, context or browser has been closed: target closed"),
        ]
    )
    adapter.observe_response = MagicMock(
        return_value=BotObservation(text="Hello Alex Morgan!", response_complete=True)
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state("https://qa-app.example.test/chat")

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-c3", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BROWSER_AUTOMATION_ERROR
    assert "BROWSER_AUTOMATION_ERROR" in result.stop_reason
    assert "SESSION_EXPIRED_OR_CHAT_LOST" not in result.stop_reason
    assert result.defects == []


def test_item_c4_browser_crash_reports_browser_automation_error(tmp_path: Path):
    """
    If the browser crashes during action execution, classify as BROWSER_AUTOMATION_ERROR.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock(
        side_effect=[
            None,
            RuntimeError("Browser process has crashed unexpectedly"),
        ]
    )
    adapter.observe_response = MagicMock(
        return_value=BotObservation(text="Hello Alex Morgan!", response_complete=True)
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state("https://qa-app.example.test/chat")

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Monday",
                "reasoning": "Day",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "date",
                    "requested_fact_key": "day",
                    "addressed_turn_id": 2,
                },
            },
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-c4", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222")
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    assert result.stop_condition == StopCondition.BROWSER_AUTOMATION_ERROR
    assert "BROWSER_AUTOMATION_ERROR" in result.stop_reason
    assert "SESSION_EXPIRED_OR_CHAT_LOST" not in result.stop_reason


def test_item_c5_first_turn_failure_is_not_session_expiry(tmp_path: Path):
    """
    If send fails on turn 1 (no prior successful chatbot exchange), it must NOT be
    classified as SESSION_EXPIRED_OR_CHAT_LOST.
    """
    existing_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_fake_context(pages=[existing_page])
    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    adapter.send_message = MagicMock(
        side_effect=RuntimeError("chatbot input element could not be resolved")
    )

    observer = MagicMock(spec=PageObserver)
    observer.observe.return_value = _chat_page_state("https://qa-app.example.test/chat")

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Alex Morgan",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            }
        ]
    )

    readiness_mock = MagicMock()
    from backend.app.domain.models.navigation import ChatbotReadinessStatus
    readiness_mock.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        chat_input_candidate=None,
        launcher_candidate=None,
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        readiness_detector=readiness_mock,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_scenario(scenario_id="scen-c5", browser_mode="CDP_ATTACHED", cdp_url="http://127.0.0.1:9222", max_actions=1)
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        result = agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat")

    # Does NOT halt as SESSION_EXPIRED_OR_CHAT_LOST
    assert "SESSION_EXPIRED_OR_CHAT_LOST" not in result.stop_reason


# ===========================================================================
# Targeted Corrections — Section D: Playwright CDP Adapter Hardening
# ===========================================================================

def test_item_d1_attachment_exception_sanitizes_credentials_and_tokens():
    """
    Attachment exceptions must never leak endpoint credentials or query tokens.
    """
    raw_error_msg = "Failed to connect to ws://admin:secretPass123@127.0.0.1:9222/devtools/page/xyz?token=privateToken456: connection refused"
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.side_effect = Exception(raw_error_msg)
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        with pytest.raises(RuntimeError) as exc_info:
            adapter.start(
                browser_mode=BrowserMode.CDP_ATTACHED,
                cdp_url="http://admin:secretPass123@127.0.0.1:9222",
            )

        err_str = str(exc_info.value)
        assert "secretPass123" not in err_str
        assert "privateToken456" not in err_str
        assert "***@127.0.0.1:9222" in err_str


def test_item_d2_popup_handler_ignores_unrelated_same_site_popup():
    """
    Popup handler must ignore same-site popups that do not have chat signals or match preferred URL.
    """
    main_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    # Same-site popup (e.g. Terms of Service, has buttons and links, but NO chat signals)
    same_site_popup = _make_fake_page("https://qa-app.example.test/terms", has_chat_signals=False)
    ctx = _make_fake_context(pages=[main_page])

    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222")
        assert adapter.page is main_page

        ctx.emit("page", same_site_popup)
        # Must NOT switch to same_site_popup
        assert adapter.page is main_page
        assert len(adapter._popup_switch_events) == 0


def test_item_d3_popup_handler_ignores_unrelated_external_popup():
    """
    Popup handler must ignore external popups with no chat signals.
    """
    main_page = _make_fake_page("https://qa-app.example.test/chat", has_chat_signals=True)
    external_popup = _make_fake_page("https://partner-portal.example.org/dashboard", has_chat_signals=False)
    ctx = _make_fake_context(pages=[main_page])

    mock_browser = MagicMock(contexts=[ctx])
    mock_pw = MagicMock()
    mock_pw.chromium.connect_over_cdp.return_value = mock_browser
    mock_pw_cm = MagicMock(start=MagicMock(return_value=mock_pw))

    adapter = PlaywrightAdapter()
    with patch("backend.app.infrastructure.target.playwright_adapter.sync_playwright", return_value=mock_pw_cm):
        adapter.start(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222")
        assert adapter.page is main_page

        ctx.emit("page", external_popup)
        # Must NOT switch to external_popup
        assert adapter.page is main_page
        assert len(adapter._popup_switch_events) == 0


def test_item_d4_create_context_without_attachment_fails_clearly():
    """
    Calling create_context() with CDP_ATTACHED mode without an established CDP attachment
    must fail cleanly and must NOT alter ownership flags.
    """
    adapter = PlaywrightAdapter()
    # Simulate an isolated browser already launched
    mock_browser = MagicMock()
    adapter._browser = mock_browser
    adapter._is_cdp_attached = False
    adapter._owns_browser = True
    adapter._owns_context = True
    adapter._owns_page = True

    with pytest.raises(RuntimeError, match="CDP attachment must be established via start"):
        adapter.create_context(
            execution_id="exec-unattached",
            scenario_id="scen-unattached",
            config=SessionConfig(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url="http://127.0.0.1:9222"),
        )

    # Ownership flags must NOT have been flipped to False
    assert adapter._owns_browser is True
    assert adapter._owns_context is True
    assert adapter._owns_page is True


def test_item_d5_diagnostics_listener_failures_are_logged(caplog: pytest.LogCaptureFixture):
    """
    Diagnostics-listener registration failures must be observable through logging.
    """
    page = MagicMock()
    page.on.side_effect = RuntimeError("Failed to attach console listener")

    adapter = PlaywrightAdapter()
    adapter._page = page

    import logging
    with caplog.at_level(logging.WARNING):
        adapter._attach_diagnostics_listeners(reset_telemetry=True)

    assert any("Failed to register diagnostics listeners on page" in r.message for r in caplog.records)
