"""
Unit tests for Observer Robustness (Normalized Containment/Similarity & Multi-paragraph/List Replies).

Validates:
  1. User bubble matching by normalized containment/similarity:
     Handles prefixes ("You:"), timestamps ("10:45 AM"), and trailing whitespace without failing.
  2. Multi-paragraph and list replies are kept as ONE message:
     Does not split into constituent leaf elements (<p>, <li>, <ul>, <ol>).
"""
from pathlib import Path
import pytest

from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_D = FIXTURES_DIR / "fixture_d_user_prefixes_timestamps.html"
FIXTURE_E = FIXTURES_DIR / "fixture_e_multiparagraph_list.html"


@pytest.fixture(scope="module")
def browser_adapter():
    """Headless PlaywrightAdapter instance for observer robustness testing."""
    adapter = PlaywrightAdapter()
    adapter.start(headless=True)
    yield adapter
    adapter.stop()


class TestObserverRobustness:
    """Tests for user bubble signature learning robustness and message structure preservation."""

    def test_user_bubble_prefixes_and_timestamps(self, browser_adapter):
        """
        Fixture D: User message rendered with 'You: ' prefix, timestamp '10:45 AM', and whitespace.
        Observer must find the user bubble via normalized containment/similarity, exclude it,
        and cleanly observe the genuine bot reply without echo.
        """
        browser_adapter.navigate(FIXTURE_D.as_uri())
        sent = "Ravi Kumar"
        browser_adapter.send_message(sent)

        # Verify user node was identified despite "You:" prefix and timestamp
        eval_state = browser_adapter.page.evaluate("() => window.__chatqa_state")
        assert eval_state is not None, "window.__chatqa_state was not initialized"
        user_node_found = browser_adapter.page.evaluate(
            "() => !!document.querySelector('[data-chatqa-user-node]')"
        )
        assert user_node_found, "User node with data-chatqa-user-node was not found for prefix/timestamp bubble"

        # Observe bot response
        result = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not result.timed_out, "Observer timed out waiting for bot reply"
        assert result.text, "Observed empty reply text"
        assert result.text != sent, "Observer returned sent text instead of bot reply"
        assert "You:" not in result.text, f"Bot reply contained user prefix: {result.text}"
        assert "Got your input" in result.text, f"Expected bot confirmation, got: {result.text}"

    def test_multiparagraph_and_list_kept_as_one_message(self, browser_adapter):
        """
        Fixture E: Bot replies with a single bubble containing 3 <p> tags and 3 <li> tags.
        Observer must keep all paragraphs and list items as ONE single message,
        not splitting into 5 or 6 separate candidate messages.
        """
        browser_adapter.navigate(FIXTURE_E.as_uri())
        sent = "yes"
        browser_adapter.send_message(sent)

        # Observe bot response
        result = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not result.timed_out, "Observer timed out waiting for multi-paragraph bot reply"
        assert result.text, "Observed empty reply text"

        # Check candidate counts via evaluation script
        eval_counts = browser_adapter.page.evaluate(
            browser_adapter._STREAMING_OBSERVER_SCRIPT,
            {
                "botSelector": browser_adapter.bot_message_selector,
                "chatContainerSelector": browser_adapter.chat_container_selector,
            }
        )
        deduped_count = eval_counts.get("dedupedBotCount", 0)

        # Crucial check: Must be exactly ONE message bubble, NOT 5 or 6 split leaf elements
        assert deduped_count == 1, (
            f"Expected exactly 1 deduped message for multi-paragraph/list reply, but got {deduped_count}"
        )

        # Verify all paragraphs and list items are preserved inside that ONE message text
        reply_text = result.text
        assert "Thank you for confirming" in reply_text
        assert "Here are your available service options" in reply_text
        assert "General Pediatric Consultation" in reply_text
        assert "Urgent Pediatric Care" in reply_text
        assert "Specialist Follow-up" in reply_text
        assert "Please select 1, 2, or 3" in reply_text
