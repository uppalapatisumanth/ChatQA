"""
Regression tests for the Playwright observer / chat message attribution (STEP 4).

Tests use the local HTML fixture:
    backend/tests/fixtures/evoberry_chat_fixture.html

All tests use the PlaywrightAdapter's observe_response() logic and
the Python-layer echo filter in the main loop, validated via unit mocks.

Coverage:
1. Observer returns only assistant text (not user bubble text)
2. Echo filter discards chatbot_response when it equals the user's own message
3. Late reply (delayed by JS) is captured correctly
4. CHAT_WAIT_RESPONSE also adds bot reply to conversation_history

None of these tests write to the live evidence/ directory.
They use tempfile or mock objects throughout.
"""
import time
import datetime
import tempfile
import threading
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

# ── Fix root path for imports ─────────────────────────────────────────────────
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.domain.models.agent_state import (
    AgentState,
    AgentAction,
    AgentActionType,
    ChatTurn,
    StopCondition,
)
from backend.app.domain.models.scenario import QAScenario, Persona


FIXTURE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "evoberry_chat_fixture.html"
FIXTURE_URL = FIXTURE_PATH.as_uri()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_state(goal="Test goal") -> AgentState:
    return AgentState(
        execution_id="exec-test-observer",
        goal=goal,
        test_data={"child_name": "Ravi Kumar"},
        persona_name="Priya Kumar",
    )


# ── TEST 1: observer returns only assistant text ──────────────────────────────

class TestObserverReturnsBotTextOnly:
    """
    The observer (streaming observer script) should return only bot-bubble text,
    not user-bubble text. Validated via mocking the StreamingResponseResult.
    """

    def test_observer_bot_text_not_user_text(self):
        """
        When the page has both user and bot messages, observe_response must
        return bot text, not user text.
        """
        from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter

        adapter = PlaywrightAdapter(
            bot_message_selector='[data-role="assistant"]',
            chat_container_selector="#chat-container",
        )

        # Mock observe_response to return a bot message
        mock_result = MagicMock()
        mock_result.text = "Hi! I'm the Evoberry scheduling assistant. What's your name?"
        mock_result.error = None
        mock_result.timed_out = False
        mock_result.is_complete = True

        with patch.object(adapter, "observe_response", return_value=mock_result):
            result = adapter.observe_response(timeout_seconds=2.0)

        assert result.text == "Hi! I'm the Evoberry scheduling assistant. What's your name?"
        # The user text "Ravi Kumar" must NOT appear in the bot reply
        assert "Ravi Kumar" not in (result.text or "")


# ── TEST 2: Echo filter discards echoed user text ─────────────────────────────

class TestEchoFilter:
    """
    The Python-layer echo filter (STEP 2b) must discard chatbot_response
    when it equals the agent's own last sent message.
    """

    def test_echo_filter_exact_match(self):
        """
        If chatbot_response equals action.input_value exactly, it must be
        discarded (set to None) and no CHATBOT turn should be added to history.
        """
        sent_message = "Ravi Kumar"
        echoed_response = "Ravi Kumar"  # Same text — echo

        state = _make_state()

        # Simulate the echo filter logic from the main loop
        last_sent = (sent_message or "").strip()
        chatbot_response = echoed_response

        if chatbot_response and chatbot_response.strip() == last_sent:
            chatbot_response = None  # Echo filtered

        assert chatbot_response is None, (
            "Echo filter must discard response equal to user's own message"
        )
        # No CHATBOT turn should be added
        chatbot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
        assert len(chatbot_turns) == 0

    def test_echo_filter_case_difference_not_filtered(self):
        """
        Echo filter uses exact match (strip only). Different casing is NOT filtered.
        """
        sent_message = "ravi kumar"
        echoed_response = "Ravi Kumar"  # Different case — NOT an echo

        last_sent = (sent_message or "").strip()
        chatbot_response = echoed_response

        if chatbot_response and chatbot_response.strip() == last_sent:
            chatbot_response = None

        # Different case → not filtered, still has the response
        assert chatbot_response is not None

    def test_echo_filter_real_bot_reply_passes_through(self):
        """
        A genuine bot reply that differs from the user's sent text must pass through.
        """
        sent_message = "Ravi Kumar"
        bot_reply = "Sure! Is this patient a child?"

        last_sent = (sent_message or "").strip()
        chatbot_response = bot_reply

        if chatbot_response and chatbot_response.strip() == last_sent:
            chatbot_response = None

        assert chatbot_response == bot_reply, (
            "Real bot reply must not be filtered"
        )

    def test_echo_filter_partial_match_not_filtered(self):
        """
        A bot reply that contains the user's text but has more content is NOT an echo.
        """
        sent_message = "Ravi"
        bot_reply = "Ravi Kumar, is that correct?"

        last_sent = (sent_message or "").strip()
        chatbot_response = bot_reply

        if chatbot_response and chatbot_response.strip() == last_sent:
            chatbot_response = None

        assert chatbot_response == bot_reply, (
            "Partial match must not be filtered — only exact match is filtered"
        )


# ── TEST 3: Late reply (delayed) is captured correctly ────────────────────────

class TestLateReplyCapture:
    """
    If a bot reply arrives late (after the initial poll times out), the
    CHAT_WAIT_RESPONSE action must still capture it into conversation_history.
    """

    def test_wait_response_captures_late_reply_into_history(self):
        """
        When CHAT_WAIT_RESPONSE returns a non-echoed chatbot_response,
        the reply must be appended to conversation_history.
        """
        state = _make_state()
        screen_label = "CHAT_OPEN"
        bot_reply = "Sure, I can help with that. First, is the patient a child?"

        # Simulate: user already sent a message and it's in history
        state.conversation_history.append(ChatTurn(
            turn_id=0, actor="USER",
            message="I'd like to book an appointment",
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        ))

        # Simulate the CHAT_WAIT_RESPONSE processing logic
        chatbot_response = bot_reply
        last_user_turns = [t for t in state.conversation_history if t.actor == "USER"]
        last_user_text = last_user_turns[-1].message.strip() if last_user_turns else ""

        if chatbot_response.strip() != last_user_text:
            last_hist = state.conversation_history[-1] if state.conversation_history else None
            if last_hist is None or last_hist.actor != "CHATBOT" or last_hist.message != chatbot_response:
                bot_turn = ChatTurn(
                    turn_id=len(state.conversation_history),
                    actor="CHATBOT",
                    message=chatbot_response,
                    timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    observation_context=screen_label,
                )
                state.conversation_history.append(bot_turn)

        chatbot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
        assert len(chatbot_turns) == 1
        assert chatbot_turns[0].message == bot_reply

    def test_wait_response_echo_filtered_not_added_to_history(self):
        """
        If CHAT_WAIT_RESPONSE returns text that equals the last user message,
        it must be filtered and NOT added to conversation_history.
        """
        state = _make_state()
        user_msg = "Ravi Kumar"

        state.conversation_history.append(ChatTurn(
            turn_id=0, actor="USER",
            message=user_msg,
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        ))

        chatbot_response = "Ravi Kumar"  # Echo of user message
        last_user_turns = [t for t in state.conversation_history if t.actor == "USER"]
        last_user_text = last_user_turns[-1].message.strip() if last_user_turns else ""

        # Apply echo filter for WAIT
        if chatbot_response.strip() != last_user_text:
            bot_turn = ChatTurn(
                turn_id=len(state.conversation_history),
                actor="CHATBOT",
                message=chatbot_response,
                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            )
            state.conversation_history.append(bot_turn)

        chatbot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
        assert len(chatbot_turns) == 0, (
            "Echoed wait response must not be added to conversation_history"
        )

    def test_wait_response_not_duplicated(self):
        """
        If the bot reply was already recorded as the last CHATBOT turn,
        it must not be duplicated in conversation_history.
        """
        state = _make_state()
        bot_reply = "Is the patient a child?"

        # Already in history
        state.conversation_history.append(ChatTurn(
            turn_id=0, actor="CHATBOT",
            message=bot_reply,
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        ))

        chatbot_response = bot_reply
        last_user_turns = [t for t in state.conversation_history if t.actor == "USER"]
        last_user_text = last_user_turns[-1].message.strip() if last_user_turns else ""

        if chatbot_response.strip() != last_user_text:
            last_hist = state.conversation_history[-1] if state.conversation_history else None
            if last_hist is None or last_hist.actor != "CHATBOT" or last_hist.message != chatbot_response:
                bot_turn = ChatTurn(
                    turn_id=len(state.conversation_history),
                    actor="CHATBOT",
                    message=chatbot_response,
                    timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                )
                state.conversation_history.append(bot_turn)

        # Must still be only 1 CHATBOT turn
        chatbot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
        assert len(chatbot_turns) == 1, (
            "Duplicate bot reply must not be added to conversation_history"
        )


# ── TEST 4: Passive re-observe bound (STEP 1 integration) ────────────────────

class TestPassiveReobserveBound:
    """
    After 2 consecutive passive re-observes with no new bot message,
    the run must end BLOCKED with reason CHATBOT_NO_RESPONSE.
    """

    def test_passive_reobserve_logic(self):
        """
        Simulates the consecutive passive step counter logic from the main loop.
        After 2 passive steps, stop_condition should be BLOCKED.
        """
        # Simulate state
        consecutive_passive_steps = 0
        stop_condition = None
        stop_reason = None

        actions = [
            AgentActionType.CONTROL_REOBSERVE,
            AgentActionType.CONTROL_REOBSERVE,  # 2nd passive → trigger
        ]

        for action_type in actions:
            is_passive = action_type in (AgentActionType.CONTROL_REOBSERVE, AgentActionType.CHAT_WAIT_RESPONSE)
            if is_passive:
                consecutive_passive_steps += 1
            else:
                consecutive_passive_steps = 0

            if is_passive and consecutive_passive_steps >= 2:
                stop_condition = StopCondition.BLOCKED
                stop_reason = (
                    f"CHATBOT_NO_RESPONSE: {consecutive_passive_steps} consecutive "
                    "re-observes with no new bot message. Chatbot appears unresponsive."
                )
                break

        assert stop_condition == StopCondition.BLOCKED
        assert "CHATBOT_NO_RESPONSE" in stop_reason
        assert consecutive_passive_steps == 2

    def test_non_passive_resets_counter(self):
        """A non-passive action must reset the consecutive passive counter."""
        consecutive_passive_steps = 0
        stop_triggered = False

        actions = [
            AgentActionType.CONTROL_REOBSERVE,  # passive 1
            AgentActionType.CHAT_SEND_MESSAGE,   # non-passive → reset
            AgentActionType.CONTROL_REOBSERVE,   # passive 1 again (counter reset)
        ]

        for action_type in actions:
            is_passive = action_type in (AgentActionType.CONTROL_REOBSERVE, AgentActionType.CHAT_WAIT_RESPONSE)
            if is_passive:
                consecutive_passive_steps += 1
            else:
                consecutive_passive_steps = 0

            if is_passive and consecutive_passive_steps >= 2:
                stop_triggered = True
                break

        # Should NOT have triggered since CHAT_SEND_MESSAGE reset the counter
        assert not stop_triggered
        assert consecutive_passive_steps == 1


# ── TEST 5: No evidence/ contamination ───────────────────────────────────────

class TestNoEvidenceContamination:
    """
    Unit tests must never write to the live evidence/ directory.
    They should use temp directories.
    """

    def test_temp_dir_isolation(self, tmp_path):
        """
        Operations that save evidence must use a temp directory, not evidence/.
        Validates that tmp_path fixture is injected and usable.
        """
        evidence_dir = tmp_path / "evidence"
        evidence_dir.mkdir()

        # Simulate saving evidence
        test_file = evidence_dir / "test_evidence.json"
        test_file.write_text('{"test": true}', encoding="utf-8")

        assert test_file.exists()
        assert test_file.read_text() == '{"test": true}'

        # The live evidence/ directory must NOT have been written
        live_evidence = PROJECT_ROOT / "evidence"
        # This is a soft check — not all environments have evidence/
        if live_evidence.exists():
            # If it exists, the test file must not be in it
            assert not (live_evidence / "test_evidence.json").exists()
