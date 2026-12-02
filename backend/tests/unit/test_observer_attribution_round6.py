"""
Unit tests for Round 6 Observer Fixes:
1. Bot reply quoting user's text ("Thanks, Ravi Kumar noted") is not excluded or misattributed.
2. Identical consecutive bot replies ("⚠️ Something went wrong. Please try again.") are both detected as new replies.
3. Short user inputs ("yes", "7") are properly identified by exact equality.
"""
from pathlib import Path
import pytest

from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_F = FIXTURES_DIR / "fixture_f_bot_quotes_user.html"
FIXTURE_G = FIXTURES_DIR / "fixture_g_identical_consecutive_replies.html"
FIXTURE_H = FIXTURES_DIR / "fixture_h_short_user_inputs.html"


@pytest.fixture(scope="module")
def browser_adapter():
    """Headless PlaywrightAdapter instance."""
    adapter = PlaywrightAdapter()
    adapter.start(headless=True)
    yield adapter
    adapter.stop()


class TestObserverAttributionRound6:
    """Validates node-identity snapshotting, exact user node equality, and quote resilience."""

    def test_bot_quotes_user_text_detected(self, browser_adapter):
        """
        Fixture F: Bot reply quotes the user's text verbatim:
        User: 'Ravi Kumar' -> Bot: 'Thanks, Ravi Kumar noted. Is the patient a child?'
        Observer must not exclude bot reply via text containment.
        """
        browser_adapter.navigate(FIXTURE_F.as_uri())
        sent = "Ravi Kumar"
        browser_adapter.send_message(sent)

        # Check user node was stamped
        user_node_exists = browser_adapter.page.evaluate(
            "() => !!document.querySelector('[data-chatqa-user-node]')"
        )
        assert user_node_exists, "User node was not tagged"

        # Observe response
        result = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not result.timed_out, "Observer timed out waiting for bot reply quoting user"
        assert result.text, "Observed empty text"
        assert "Thanks, Ravi Kumar noted. Is the patient a child?" in result.text
        assert result.text != sent

    def test_identical_consecutive_bot_replies(self, browser_adapter):
        """
        Fixture G: Bot sends identical consecutive messages across two turns:
        Turn 1: '⚠️ Something went wrong. Please try again.'
        Turn 2: '⚠️ Something went wrong. Please try again.'
        Observer must detect both turns as new replies via node-identity snapshotting.
        """
        browser_adapter.navigate(FIXTURE_G.as_uri())

        # Turn 1
        browser_adapter.send_message("Ravi Kumar")
        res1 = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not res1.timed_out, "Turn 1 timed out"
        assert "Something went wrong" in res1.text

        # Turn 2: send new input, bot returns same error
        browser_adapter.send_message("7")
        res2 = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not res2.timed_out, "Turn 2 timed out on identical consecutive message"
        assert "Something went wrong" in res2.text

    def test_short_user_inputs_exact_matching(self, browser_adapter):
        """
        Fixture H: Short inputs ('yes', '7').
        User node is matched by exact equality, not containment.
        Both replies are captured cleanly.
        """
        browser_adapter.navigate(FIXTURE_H.as_uri())

        # Turn 1: 'yes'
        browser_adapter.send_message("yes")
        res1 = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not res1.timed_out, "Turn 1 ('yes') timed out"
        assert "child’s age" in res1.text.lower() or "age" in res1.text.lower()

        # Turn 2: '7'
        browser_adapter.send_message("7")
        res2 = browser_adapter.observe_response(timeout_seconds=5.0)
        assert not res2.timed_out, "Turn 2 ('7') timed out"
        assert "pediatric department" in res2.text.lower()
