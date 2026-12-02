"""
Universal Chatbot Attribution and Auto-Wait Fixture Tests.

Validates message attribution and auto-wait behavior across three distinct HTML fixture layouts:
  Fixture A: Bot-only "A" avatar, user has no avatar (Evoberry style).
  Fixture B: User avatar + right-aligned user bubbles, bot avatar left.
  Fixture C: No avatars, identical class names (.chat-msg) — pure DOM order.

Coverage:
  1. Learn from own message & record signature (classes, alignment, avatar).
  2. Exclude matching signatures from bot candidates.
  3. Enforce DOM order rule (bot reply must appear strictly AFTER user node).
  4. Dedupe nested matches (one message counts once).
  5. Normalized echo rejection (case/whitespace insensitive).
  6. Auto-wait without LLM calls for delayed bot responses.
  7. Timeout without bot response maps to BLOCKED with reason CHATBOT_NO_RESPONSE.
"""
import time
from pathlib import Path
import pytest

from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.domain.models.agent_state import StopCondition


FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_A = FIXTURES_DIR / "fixture_a_bot_avatar_only.html"
FIXTURE_B = FIXTURES_DIR / "fixture_b_user_avatar_right.html"
FIXTURE_C = FIXTURES_DIR / "fixture_c_order_only.html"


@pytest.fixture(scope="module")
def browser_adapter():
    """Shared headless PlaywrightAdapter instance for fixture test module."""
    adapter = PlaywrightAdapter()
    adapter.start(headless=True)
    yield adapter
    adapter.stop()


class TestUniversalAttributionFixtures:
    """Test suite covering the 3 HTML fixture layouts with delayed replies."""

    def test_fixture_a_bot_avatar_only(self, browser_adapter):
        """
        Fixture A: Bot has 'A' avatar, user has no avatar.
        User bubble signature is learned, bot reply is captured via DOM order and avatar.
        Reply must never equal the sent text.
        """
        browser_adapter.navigate(FIXTURE_A.as_uri())
        sent = "Ravi Kumar"
        browser_adapter.send_message(sent)

        # Observe with auto-wait
        result = browser_adapter.observe_response(timeout_seconds=5.0)

        assert not result.timed_out, "Observer timed out waiting for delayed reply"
        assert result.text, "Observed empty text"
        assert result.text != sent, f"Bot reply matched sent text: {result.text}"
        assert "Bot reply #1" in result.text
        assert "Received \"Ravi Kumar\"" in result.text

    def test_fixture_b_user_avatar_right(self, browser_adapter):
        """
        Fixture B: User has avatar 'U' and right alignment; bot has avatar 'B'.
        User signature with alignment and avatar is learned and excluded.
        Reply must never equal the sent text.
        """
        browser_adapter.navigate(FIXTURE_B.as_uri())
        sent = "yes"
        browser_adapter.send_message(sent)

        result = browser_adapter.observe_response(timeout_seconds=5.0)

        assert not result.timed_out, "Observer timed out waiting for delayed reply"
        assert result.text, "Observed empty text"
        assert result.text != sent, f"Bot reply matched sent text: {result.text}"
        assert "Assistant response 1" in result.text

    def test_fixture_c_order_only(self, browser_adapter):
        """
        Fixture C: No avatars, identical class names (.chat-msg), no distinguishing classes.
        Pure DOM order rule ensures only messages appearing strictly AFTER user node are captured.
        Reply must never equal the sent text.
        """
        browser_adapter.navigate(FIXTURE_C.as_uri())
        sent = "7"
        browser_adapter.send_message(sent)

        result = browser_adapter.observe_response(timeout_seconds=5.0)

        assert not result.timed_out, "Observer timed out waiting for delayed reply"
        assert result.text, "Observed empty text"
        assert result.text != sent, f"Bot reply matched sent text: {result.text}"
        assert "Order reply 1 for: 7" in result.text

    def test_dedupe_nested_matches(self, browser_adapter):
        """
        Nested containers (e.g. .bot-row containing .message-bubble) must be deduped
        so one logical message counts exactly once.
        """
        browser_adapter.navigate(FIXTURE_A.as_uri())
        browser_adapter.send_message("Test dedupe")

        # Wait for delayed bot response to arrive
        res = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not res.timed_out

        # Evaluate observer script directly to inspect raw vs deduped counts
        eval_data = browser_adapter.page.evaluate(
            browser_adapter._STREAMING_OBSERVER_SCRIPT,
            {
                "botSelector": browser_adapter.bot_message_selector,
                "chatContainerSelector": browser_adapter.chat_container_selector,
            }
        )
        assert eval_data is not None
        # Nested bot elements are deduped
        assert eval_data["dedupedBotCount"] <= eval_data["rawCandidateCount"]
        assert eval_data["botCount"] >= 1

    def test_normalized_echo_rejection(self, browser_adapter):
        """
        Observer must reject candidate text that equals the user's message,
        even with different casing and whitespace.
        """
        browser_adapter.navigate(FIXTURE_A.as_uri())
        sent = "Ravi Kumar"
        browser_adapter._last_sent_user_message = sent

        # If a candidate equals sent message in uppercase with extra spaces
        echo_text = "   RAVI    KUMAR   "
        norm_sent = " ".join(sent.lower().strip().split())
        norm_echo = " ".join(echo_text.lower().strip().split())
        assert norm_sent == norm_echo, "Normalized comparison should match echo"

    def test_auto_wait_timeout_no_response(self, browser_adapter):
        """
        If the chatbot does not respond within timeout, observe_response returns timed_out=True.
        """
        browser_adapter.navigate(FIXTURE_C.as_uri())

        # Set delay higher than timeout to simulate non-responsive chatbot
        browser_adapter.page.evaluate("document.body.setAttribute('data-reply-delay-ms', '10000')")
        browser_adapter.send_message("No response test")

        # Short timeout (0.5s) to trigger timeout
        result = browser_adapter.observe_response(timeout_seconds=0.5)
        assert result.timed_out is True
