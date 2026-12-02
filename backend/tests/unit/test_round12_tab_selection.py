"""
Round 12 Unit Tests — Deterministic Multiple Tab Selection.

Tests:
1. One matching chatbot tab is selected deterministically.
2. Multiple matching chatbot tabs without preferred_url raises ambiguous error (never silently picks).
3. Multiple matching chatbot tabs disambiguated by preferred_url selects the preferred tab.
4. Unrelated tabs (without chat signals) do not preempt chatbot tab.
5. Closed tabs are ignored.
6. No matching/usable tab raises clear error.
7. Newly opened popup with chat signals switches active page without closing original.
8. Newly opened popup without chat signals or preferred URL match is ignored.
"""
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import MagicMock, patch
import pytest

from backend.app.domain.models.session import BrowserMode
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


def _make_mock_page(
    url: str = "https://qa-app.example.test/chat",
    has_chat_signals: bool = True,
    is_closed: bool = False,
) -> MagicMock:
    page = MagicMock(name=f"MockPage<{url}>")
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
    return page


def _make_mock_context(pages: Optional[List[MagicMock]] = None) -> MagicMock:
    ctx = MagicMock(name="MockBrowserContext")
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


def test_01_single_matching_chatbot_tab_selected():
    blank = _make_mock_page("about:blank", has_chat_signals=False)
    chat = _make_mock_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_mock_context([blank, chat])

    adapter = PlaywrightAdapter()
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx],
        preferred_url=None,
    )
    assert selected_ctx is ctx
    assert selected_page is chat


def test_02_multiple_matching_chatbot_tabs_raises_ambiguity_error():
    chat_a = _make_mock_page("https://qa-app.example.test/support/chat-a", has_chat_signals=True)
    chat_b = _make_mock_page("https://qa-app.example.test/support/chat-b", has_chat_signals=True)
    ctx = _make_mock_context([chat_a, chat_b])

    adapter = PlaywrightAdapter()
    # No preferred URL provided: must NOT silently pick an arbitrary tab!
    with pytest.raises(RuntimeError, match="Ambiguous matching tabs detected"):
        adapter._select_attached_context_and_page(
            contexts=[ctx],
            preferred_url=None,
        )


def test_03_multiple_matching_chatbot_tabs_disambiguated_by_preferred_url():
    chat_a = _make_mock_page("https://qa-app.example.test/support/chat-a", has_chat_signals=True)
    chat_b = _make_mock_page("https://qa-app.example.test/support/chat-b", has_chat_signals=True)
    ctx = _make_mock_context([chat_a, chat_b])

    adapter = PlaywrightAdapter()
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx],
        preferred_url="https://qa-app.example.test/support/chat-b",
    )
    assert selected_ctx is ctx
    assert selected_page is chat_b


def test_04_unrelated_tab_does_not_preempt_chatbot_tab():
    unrelated = _make_mock_page("https://internal.example.org/docs", has_chat_signals=False)
    chat = _make_mock_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx = _make_mock_context([unrelated, chat])

    adapter = PlaywrightAdapter()
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx],
        preferred_url=None,
    )
    assert selected_page is chat


def test_05_closed_tab_is_ignored():
    closed_chat = _make_mock_page("https://qa-app.example.test/chat-old", has_chat_signals=True, is_closed=True)
    open_chat = _make_mock_page("https://qa-app.example.test/chat-new", has_chat_signals=True, is_closed=False)
    ctx = _make_mock_context([closed_chat, open_chat])

    adapter = PlaywrightAdapter()
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx],
        preferred_url=None,
    )
    assert selected_page is open_chat


def test_06_no_usable_page_fails_cleanly():
    blank = _make_mock_page("about:blank", has_chat_signals=False)
    devtools = _make_mock_page("devtools://devtools/bundled/inspector.html", has_chat_signals=False)
    ctx = _make_mock_context([blank, devtools])

    adapter = PlaywrightAdapter()
    with pytest.raises(RuntimeError, match="No usable non-blank application page found"):
        adapter._select_attached_context_and_page(
            contexts=[ctx],
            preferred_url=None,
        )


def test_07_popup_switch_on_new_page_with_chat_signals():
    launcher = _make_mock_page("https://qa-app.example.test/portal", has_chat_signals=False)
    popup_chat = _make_mock_page("https://qa-app.example.test/live-chat", has_chat_signals=True)
    ctx = _make_mock_context([launcher])

    adapter = PlaywrightAdapter()
    adapter._page = launcher
    adapter._preferred_url = "https://qa-app.example.test/portal"

    switched = adapter._handle_new_context_page(popup_chat)
    assert switched is True
    assert adapter.page is popup_chat
    launcher.close.assert_not_called()


def test_08_popup_switch_ignores_unrelated_popup():
    chat_main = _make_mock_page("https://qa-app.example.test/chat", has_chat_signals=True)
    unrelated_popup = _make_mock_page("https://ads.partner.example.org/banner", has_chat_signals=False)
    ctx = _make_mock_context([chat_main])

    adapter = PlaywrightAdapter()
    adapter._page = chat_main
    adapter._preferred_url = "https://qa-app.example.test/chat"

    switched = adapter._handle_new_context_page(unrelated_popup)
    assert switched is False
    assert adapter.page is chat_main


# ---------------------------------------------------------------------------
# Multi-Context Ambiguity & Determinism Tests
# ---------------------------------------------------------------------------

def test_09_multi_context_single_matching_chatbot_tab_selected():
    """One context with blank pages, second context with one matching chatbot tab."""
    ctx_blank = _make_mock_context([_make_mock_page("about:blank", has_chat_signals=False)])
    chat_page = _make_mock_page("https://qa-app.example.test/chat", has_chat_signals=True)
    ctx_chat = _make_mock_context([chat_page])

    adapter = PlaywrightAdapter()
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx_blank, ctx_chat],
        preferred_url=None,
    )
    assert selected_ctx is ctx_chat
    assert selected_page is chat_page


def test_10_multi_context_two_equally_ranked_tabs_raises_ambiguity_error():
    """Two contexts with equally ranked chatbot tabs raises ambiguity error (no silent preference)."""
    chat_a = _make_mock_page("https://qa-app.example.test/chat-a", has_chat_signals=True)
    ctx_a = _make_mock_context([chat_a])

    chat_b = _make_mock_page("https://qa-app.example.test/chat-b", has_chat_signals=True)
    ctx_b = _make_mock_context([chat_b])

    adapter = PlaywrightAdapter()
    # Must raise regardless of whether [ctx_a, ctx_b] or [ctx_b, ctx_a] is supplied
    with pytest.raises(RuntimeError, match="Ambiguous matching tabs detected"):
        adapter._select_attached_context_and_page(
            contexts=[ctx_a, ctx_b],
            preferred_url=None,
        )

    with pytest.raises(RuntimeError, match="Ambiguous matching tabs detected"):
        adapter._select_attached_context_and_page(
            contexts=[ctx_b, ctx_a],
            preferred_url=None,
        )


def test_11_multi_context_preferred_url_match_overcomes_enumeration_order():
    """One context with generic chat, another with preferred URL match: preferred is selected."""
    chat_generic = _make_mock_page("https://qa-app.example.test/chat-generic", has_chat_signals=True)
    ctx_generic = _make_mock_context([chat_generic])

    chat_preferred = _make_mock_page("https://qa-app.example.test/target-flow", has_chat_signals=True)
    ctx_preferred = _make_mock_context([chat_preferred])

    adapter = PlaywrightAdapter()
    # Enumeration order: generic first, preferred second
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx_generic, ctx_preferred],
        preferred_url="https://qa-app.example.test/target-flow",
    )
    assert selected_ctx is ctx_preferred
    assert selected_page is chat_preferred

    # Reverse enumeration order: preferred first, generic second
    selected_ctx_rev, selected_page_rev = adapter._select_attached_context_and_page(
        contexts=[ctx_preferred, ctx_generic],
        preferred_url="https://qa-app.example.test/target-flow",
    )
    assert selected_ctx_rev is ctx_preferred
    assert selected_page_rev is chat_preferred


def test_12_multi_context_unrelated_context_first_does_not_preempt_chat_context():
    """Unrelated context with higher enumeration order never preempts chatbot context."""
    unrelated1 = _make_mock_page("https://intranet.local/wiki", has_chat_signals=False)
    unrelated2 = _make_mock_page("https://docs.local/api", has_chat_signals=False)
    ctx_unrelated = _make_mock_context([unrelated1, unrelated2])

    chat_target = _make_mock_page("https://qa-app.example.test/support/bot", has_chat_signals=True)
    ctx_chat = _make_mock_context([chat_target])

    adapter = PlaywrightAdapter()
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx_unrelated, ctx_chat],
        preferred_url=None,
    )
    assert selected_ctx is ctx_chat
    assert selected_page is chat_target


def test_13_multi_context_closed_page_in_one_context_valid_in_another():
    """Closed page in first context is ignored; valid page in second context is selected."""
    closed_chat = _make_mock_page("https://qa-app.example.test/chat", has_chat_signals=True, is_closed=True)
    ctx_closed = _make_mock_context([closed_chat])

    valid_chat = _make_mock_page("https://qa-app.example.test/chat", has_chat_signals=True, is_closed=False)
    ctx_valid = _make_mock_context([valid_chat])

    adapter = PlaywrightAdapter()
    selected_ctx, selected_page = adapter._select_attached_context_and_page(
        contexts=[ctx_closed, ctx_valid],
        preferred_url=None,
    )
    assert selected_ctx is ctx_valid
    assert selected_page is valid_chat
