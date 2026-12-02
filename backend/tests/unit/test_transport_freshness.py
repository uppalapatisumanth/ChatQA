"""
Unit Tests for Generic Transport Freshness & Recovery Mechanism.

Covers:
  Test A: Active transport -> normal send without recovery.
  Test B: Stale / disconnected transport -> generic recovery -> exactly one send.
  Test C: Recovery failure -> safe abort without blind click -> RuntimeError.
  Test D: Recovery does not duplicate user message nodes or submissions (exactly-one send guarantee).
  Test E: Long simulated LLM delay (45s idle) followed by chat_send_message triggers recovery and succeeds.
  Test F: Existing non-chat browser actions (browser_click, browser_type, browser_scroll) are completely unaffected.
  Test Regression Sequence: Multi-turn simulation of 'Ravi Kumar' -> 'child question' -> 'Yes' passing through transport recovery.
"""
import time
from unittest.mock import MagicMock, patch
import pytest

from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    StopCondition,
)
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    NavigationAction,
    NavigationActionType,
)
from backend.app.domain.models.conversation import BotObservation
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


def _build_mock_adapter():
    """Helper to construct a PlaywrightAdapter with mocked page and locators."""
    adapter = PlaywrightAdapter()
    
    # Mock Page
    mock_page = MagicMock()
    mock_page.url = "https://test.example.com/chat"
    mock_page.frames = []
    mock_page.main_frame = mock_page
    mock_page.screenshot = MagicMock()
    
    # Mock Input Locator
    mock_input = MagicMock()
    mock_input.is_visible.return_value = True
    mock_input.is_enabled.return_value = True
    mock_input.evaluate.return_value = ""
    mock_input.fill = MagicMock()
    mock_input.press = MagicMock()
    mock_input.focus = MagicMock()
    mock_input.click = MagicMock()
    mock_input.count.return_value = 1
    mock_input.first = mock_input
    mock_input.nth.return_value = mock_input
    
    # Mock Send Button Locator
    mock_btn = MagicMock()
    mock_btn.is_visible.return_value = True
    mock_btn.is_enabled.return_value = True
    mock_btn.click = MagicMock()
    mock_btn.evaluate.return_value = {"tagName": "BUTTON"}
    mock_btn.count.return_value = 1
    mock_btn.first = mock_btn

    # Mock Generic Reconnect/Retry Locator (default not found)
    mock_retry_btn = MagicMock()
    mock_retry_btn.count.return_value = 0
    mock_retry_btn.first = mock_retry_btn
    mock_retry_btn.is_visible.return_value = False

    def locator_side_effect(selector):
        if any(r in selector for r in ("Reconnect", "Retry", "Try again")):
            return mock_retry_btn
        if any(b in selector for b in ("button.send-btn", "submit", "send")):
            return mock_btn
        return mock_input

    mock_page.locator.side_effect = locator_side_effect
    mock_page.query_selector_all.return_value = []
    mock_page.query_selector.return_value = mock_input

    # Default DOM message counts
    mock_page.evaluate.return_value = {
        "user_count": 0,
        "bot_count": 0,
        "all_count": 0,
        "sample_texts": [],
    }

    adapter._page = mock_page
    adapter.input_selector = "textarea"
    adapter.send_btn_selector = "button.send-btn"
    adapter.stale_transport_threshold = 25.0
    return adapter, mock_page, mock_input, mock_btn


# ---------------------------------------------------------------------------
# Test A: Active transport -> normal send without recovery
# ---------------------------------------------------------------------------
def test_case_a_active_transport_normal_send_without_recovery():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    
    # Active transport: activity 2 seconds ago
    adapter._last_transport_activity = time.time() - 2.0
    
    # Mock active WebSocket
    mock_ws = MagicMock()
    mock_ws.is_closed.return_value = False
    adapter._active_websockets = [mock_ws]
    
    def eval_fn(script, *args):
        if "window.__chatqa_tracked_ws" in script:
            return {"tracked_count": 1, "open_count": 1, "closed_count": 0, "last_ready_state": 1}
        return {"user_count": 0, "bot_count": 0, "all_count": 0, "sample_texts": []}

    mock_page.evaluate.side_effect = eval_fn

    adapter.send_message("Hello there")

    # Verification: recovery was NOT attempted
    diag = adapter.last_send_diagnostics
    assert diag is not None
    assert diag["transport_freshness"]["checked"] is True
    assert diag["transport_freshness"]["status_before"]["healthy"] is True
    assert diag["transport_freshness"]["recovery_attempted"] is False
    assert diag["transport_freshness"]["recovery_result"] is None

    # Verification: exactly one message fill and one send button click
    mock_input.fill.assert_called_once_with("Hello there")
    mock_btn.click.assert_called_once()


# ---------------------------------------------------------------------------
# Test B: Stale / disconnected transport -> generic recovery -> exactly one send
# ---------------------------------------------------------------------------
def test_case_b_stale_transport_recovers_and_sends_once():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    
    # Stale transport: idle 35s > 25s threshold
    adapter._last_transport_activity = time.time() - 35.0
    
    # Existing socket was closed
    mock_ws_closed = MagicMock()
    mock_ws_closed.is_closed.return_value = True
    adapter._active_websockets = [mock_ws_closed]

    reconnected = False

    def eval_fn(script, *args):
        nonlocal reconnected
        if "visibilitychange" in script or "online" in script:
            # Stage 1 awaken triggers re-connection
            reconnected = True
            mock_ws_new = MagicMock()
            mock_ws_new.is_closed.return_value = False
            adapter._active_websockets.append(mock_ws_new)
            return None
        if "window.__chatqa_tracked_ws" in script:
            if reconnected:
                return {"tracked_count": 2, "open_count": 1, "closed_count": 1, "last_ready_state": 1}
            return {"tracked_count": 1, "open_count": 0, "closed_count": 1, "last_ready_state": 3}
        return {"user_count": 0, "bot_count": 0, "all_count": 0, "sample_texts": []}

    mock_page.evaluate.side_effect = eval_fn

    adapter.send_message("Yes")

    # Verification: recovery was triggered and succeeded
    diag = adapter.last_send_diagnostics
    assert diag is not None
    assert diag["transport_freshness"]["recovery_attempted"] is True
    rec_res = diag["transport_freshness"]["recovery_result"]
    assert rec_res is not None
    assert rec_res["success"] is True
    assert rec_res["stage_reached"] == "stage_1_soft_awaken"

    # Verification: exactly one send guarantee
    mock_input.fill.assert_called_once_with("Yes")
    mock_btn.click.assert_called_once()


# ---------------------------------------------------------------------------
# Test C: Recovery failure -> safe abort without blind click -> RuntimeError
# ---------------------------------------------------------------------------
def test_case_c_recovery_failure_aborts_without_click():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    
    # Stale transport: idle 40s
    adapter._last_transport_activity = time.time() - 40.0
    
    # Broken socket that cannot recover
    mock_ws_dead = MagicMock()
    mock_ws_dead.is_closed.return_value = True
    adapter._active_websockets = [mock_ws_dead]

    def eval_fn(script, *args):
        if "window.__chatqa_tracked_ws" in script:
            # Sockets remain completely closed
            return {"tracked_count": 1, "open_count": 0, "closed_count": 1, "last_ready_state": 3}
        return {"user_count": 0, "bot_count": 0, "all_count": 0, "sample_texts": []}

    mock_page.evaluate.side_effect = eval_fn

    # Must raise RuntimeError on recovery failure
    with pytest.raises(RuntimeError) as exc_info:
        adapter.send_message("Yes")

    assert "Browser chat transport is unusable and recovery failed" in str(exc_info.value)

    # CRITICAL: send button must NEVER have been clicked
    assert mock_btn.click.call_count == 0
    # CRITICAL: input text must NEVER have been filled
    assert mock_input.fill.call_count == 0

    # Diagnostic records abort cleanly
    diag = adapter.last_send_diagnostics
    assert diag is not None
    assert diag["aborted_without_send"] is True
    assert diag["abort_reason"] == "transport_recovery_failed"
    assert diag["transport_freshness"]["recovery_attempted"] is True
    assert diag["transport_freshness"]["recovery_result"]["success"] is False


# ---------------------------------------------------------------------------
# Test D: Recovery does not duplicate user message nodes or submissions
# ---------------------------------------------------------------------------
def test_case_d_no_message_duplication_after_recovery():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    adapter._last_transport_activity = time.time() - 30.0

    mock_ws = MagicMock()
    mock_ws.is_closed.return_value = False
    adapter._active_websockets = [mock_ws]

    def eval_fn(script, *args):
        if "window.__chatqa_tracked_ws" in script:
            return {"tracked_count": 1, "open_count": 1, "closed_count": 0, "last_ready_state": 1}
        return {"user_count": 1, "bot_count": 1, "all_count": 2, "sample_texts": ["hello"]}

    mock_page.evaluate.side_effect = eval_fn

    adapter.send_message("Confirmed")

    # Assert exactly 1 call each
    assert mock_input.fill.call_count == 1
    assert mock_btn.click.call_count == 1
    assert adapter.last_send_diagnostics["1_exact_value"] == "Confirmed"


# ---------------------------------------------------------------------------
# Test E: Long simulated LLM delay (45s idle) triggers recovery and succeeds
# ---------------------------------------------------------------------------
def test_case_e_long_simulated_llm_delay_triggers_recovery():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    
    # 45 seconds of LLM thinking latency
    simulated_delay = 45.0
    adapter._last_transport_activity = time.time() - simulated_delay

    mock_ws = MagicMock()
    mock_ws.is_closed.return_value = False
    adapter._active_websockets = [mock_ws]

    def eval_fn(script, *args):
        if "window.__chatqa_tracked_ws" in script:
            return {"tracked_count": 1, "open_count": 1, "closed_count": 0, "last_ready_state": 1}
        return {"user_count": 0, "bot_count": 0, "all_count": 0, "sample_texts": []}

    mock_page.evaluate.side_effect = eval_fn

    adapter.send_message("My name is Ravi")

    diag = adapter.last_send_diagnostics
    assert diag["transport_freshness"]["recovery_attempted"] is True
    assert diag["transport_freshness"]["status_before"]["is_stale"] is True
    assert diag["transport_freshness"]["status_before"]["idle_seconds"] >= 45.0
    assert diag["transport_freshness"]["recovery_result"]["success"] is True
    mock_input.fill.assert_called_once_with("My name is Ravi")


# ---------------------------------------------------------------------------
# Test F: Existing non-chat browser actions are completely unaffected
# ---------------------------------------------------------------------------
def test_case_f_non_chat_actions_unaffected():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    
    # Transport is stale
    adapter._last_transport_activity = time.time() - 60.0

    page_state = PageState(
        url="https://test.example.com",
        title="Test",
        headings=[],
        visible_text_summary="",
        interactive_elements=[
            UIElementCandidate(
                id="btn-nav",
                tag_name="button",
                role="button",
                text="Next Page",
                is_visible=True,
                is_enabled=True,
            )
        ]
    )

    # 1. Navigation Action CLICK
    action_click = NavigationAction(
        action_type=NavigationActionType.CLICK,
        target_candidate_id="btn-nav",
    )
    mock_page.query_selector.return_value = mock_btn
    mock_page.wait_for_selector = MagicMock()
    mock_page.click = MagicMock()
    mock_page.wait_for_timeout = MagicMock()

    ok = adapter.execute_navigation_action(action_click, page_state)
    assert ok is True
    # Verify send_message was not called and no transport error occurred
    assert adapter.last_send_diagnostics is None

    # 2. Navigation Action SCROLL
    action_scroll = NavigationAction(action_type=NavigationActionType.SCROLL)
    ok_scroll = adapter.execute_navigation_action(action_scroll, page_state)
    assert ok_scroll is True


# ---------------------------------------------------------------------------
# Test Regression Sequence: Ravi Kumar -> child question -> Yes
# ---------------------------------------------------------------------------
def test_regression_sequence_ravi_kumar_child_question_yes():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()

    # Step 1: Turn 1 - Ravi Kumar (fresh transport)
    adapter._last_transport_activity = time.time() - 1.0
    mock_ws = MagicMock()
    mock_ws.is_closed.return_value = False
    adapter._active_websockets = [mock_ws]

    def eval_fn_turn1(script, *args):
        if "window.__chatqa_tracked_ws" in script:
            return {"tracked_count": 1, "open_count": 1, "closed_count": 0, "last_ready_state": 1}
        return {"user_count": 1, "bot_count": 1, "all_count": 2, "sample_texts": []}

    mock_page.evaluate.side_effect = eval_fn_turn1

    adapter.send_message("Ravi Kumar")

    # Turn 1 assertions
    assert adapter.last_send_diagnostics["1_exact_value"] == "Ravi Kumar"
    assert adapter.last_send_diagnostics["transport_freshness"]["recovery_attempted"] is False
    assert mock_input.fill.call_count == 1
    assert mock_btn.click.call_count == 1

    # Simulated bot response arrives: "Are you a parent or guardian of the child?"
    bot_obs = BotObservation(
        text="Are you a parent or guardian of the child?",
        is_complete=True,
    )
    assert "child" in bot_obs.text

    # Simulated long local LLM reasoning interval before Step 2 (38s)
    adapter._last_transport_activity = time.time() - 38.0

    # Step 2: Turn 2 - "Yes" (stale transport detected, recovered, sent)
    adapter.send_message("Yes")

    # Turn 2 assertions
    diag2 = adapter.last_send_diagnostics
    assert diag2["1_exact_value"] == "Yes"
    assert diag2["transport_freshness"]["recovery_attempted"] is True
    assert diag2["transport_freshness"]["recovery_result"]["success"] is True
    assert diag2["transport_freshness"]["recovery_result"]["stage_reached"] == "stage_1_soft_awaken"

    # Overall assertions
    assert mock_input.fill.call_count == 2
    assert mock_btn.click.call_count == 2
    assert mock_input.fill.call_args_list[0][0][0] == "Ravi Kumar"
    assert mock_input.fill.call_args_list[1][0][0] == "Yes"


def test_check_transport_freshness_direct_states():
    adapter = PlaywrightAdapter()
    
    # 1. Unstarted browser
    res = adapter.check_transport_freshness()
    assert res["healthy"] is False
    assert res["reason"] == "browser_not_started"

    # 2. Started browser, HTTP only, not stale
    mock_page = MagicMock()
    mock_page.evaluate.return_value = {"tracked_count": 0, "open_count": 0, "closed_count": 0}
    adapter._page = mock_page
    adapter._last_transport_activity = time.time() - 5.0
    res_http = adapter.check_transport_freshness()
    assert res_http["healthy"] is True
    assert res_http["has_websockets"] is False
    assert res_http["is_stale"] is False

    # 3. Started browser, HTTP only, stale
    adapter._last_transport_activity = time.time() - 30.0
    res_stale_http = adapter.check_transport_freshness()
    assert res_stale_http["healthy"] is False
    assert res_stale_http["is_stale"] is True
    assert res_stale_http["reason"] == "stale_idle"

    # 4. WebSocket disconnected
    mock_ws = MagicMock()
    mock_ws.is_closed.return_value = True
    adapter._active_websockets = [mock_ws]
    adapter._last_transport_activity = time.time() - 2.0
    mock_page.evaluate.return_value = {"tracked_count": 1, "open_count": 0, "closed_count": 1}
    res_ws_dead = adapter.check_transport_freshness()
    assert res_ws_dead["healthy"] is False
    assert res_ws_dead["ws_disconnected"] is True
    assert res_ws_dead["reason"] == "websocket_disconnected"


def test_recover_transport_stage_2_retry_button():
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    adapter._last_transport_activity = time.time() - 40.0

    mock_ws_dead = MagicMock()
    mock_ws_dead.is_closed.return_value = True
    adapter._active_websockets = [mock_ws_dead]

    # Setup generic retry button in Stage 2
    mock_retry_btn = MagicMock()
    mock_retry_btn.count.return_value = 1
    mock_retry_btn.first = mock_retry_btn
    mock_retry_btn.is_visible.return_value = True

    reconnected_via_retry = False

    def locator_side_effect(selector):
        if any(r in selector for r in ("Reconnect", "Retry", "Try again")):
            return mock_retry_btn
        if any(b in selector for b in ("button.send-btn", "submit", "send")):
            return mock_btn
        return mock_input

    mock_page.locator.side_effect = locator_side_effect

    def retry_click(*args, **kwargs):
        nonlocal reconnected_via_retry
        reconnected_via_retry = True
        mock_ws_new = MagicMock()
        mock_ws_new.is_closed.return_value = False
        adapter._active_websockets.append(mock_ws_new)

    mock_retry_btn.click.side_effect = retry_click

    def eval_fn(script, *args):
        if "window.__chatqa_tracked_ws" in script:
            if reconnected_via_retry:
                return {"tracked_count": 2, "open_count": 1, "closed_count": 1, "last_ready_state": 1}
            return {"tracked_count": 1, "open_count": 0, "closed_count": 1, "last_ready_state": 3}
        return {"user_count": 0, "bot_count": 0, "all_count": 0, "sample_texts": []}

    mock_page.evaluate.side_effect = eval_fn

    res = adapter.recover_transport(target_context=mock_page, input_locator=mock_input)
    assert res["success"] is True
    assert res["stage_reached"] == "stage_2_generic_reconnect_button"
    assert mock_retry_btn.click.call_count == 1


def test_autonomous_qa_agent_executes_transport_failure_cleanly():
    """Verify AutonomousQAAgent._execute_action handles transport recovery failure cleanly."""
    adapter, mock_page, mock_input, mock_btn = _build_mock_adapter()
    adapter._last_transport_activity = time.time() - 50.0

    mock_ws = MagicMock()
    mock_ws.is_closed.return_value = True
    adapter._active_websockets = [mock_ws]
    mock_page.evaluate.return_value = {"tracked_count": 1, "open_count": 0, "closed_count": 1, "last_ready_state": 3}

    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=adapter,
        page_observer=MagicMock(),
    )
    state = AgentState(
        execution_id="exec-transport-fail-01",
        goal="Test chatbot",
        persona_name="TestUser",
        persona_tone="neutral",
        requirements=["Requirement A"],
        conversation_history=[],
        chatbot_reached=False,
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Hello",
        reasoning="Send greeting",
        confidence=0.9,
    )

    success, error_msg, bot_resp, resp_wait_ms = agent._execute_action(
        action=action,
        page_state=None,
        state=state,
    )

    assert success is False
    assert "Browser chat transport is unusable and recovery failed" in (error_msg or "")
    assert bot_resp is None
    # Verify input fill and send click were NEVER called
    assert mock_input.fill.call_count == 0
    assert mock_btn.click.call_count == 0

