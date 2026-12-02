"""Direct verification tests for benchmark/bot profiles B0..B9 (WITHOUT ChatQA)."""

from __future__ import annotations

import json
import time
from urllib.request import Request, urlopen

import pytest
from playwright.sync_api import sync_playwright

from benchmark.bot.server import BenchmarkBotServer, ERROR_MESSAGE


@pytest.fixture(scope="module")
def bot_server():
    with BenchmarkBotServer() as srv:
        yield srv


def _post_chat(base_url: str, session_id: str, bug: str, message: str) -> dict:
    req = Request(
        f"{base_url}/api/chat",
        data=json.dumps({"session_id": session_id, "bug": bug, "message": message}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_b0_control_full_booking_flow_via_playwright(bot_server: BenchmarkBotServer):
    """B0 control: greet -> full name -> child age -> appointment type -> day -> time -> summary -> user confirms -> booked."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(bot_server.url_for("B0"))

        def send_and_wait(msg: str, expected_bot_count: int) -> str:
            page.fill("#chat-input", msg)
            page.click("#send-btn")
            page.wait_for_function(
                f"document.querySelectorAll('.bot-message').length === {expected_bot_count}",
                timeout=5000,
            )
            return page.locator(".bot-message").nth(expected_bot_count - 1).inner_text().strip()

        assert "Welcome to Sunrise Clinic" in page.locator(".bot-message").first.inner_text()
        r1 = send_and_wait("hi", 2)
        assert "What is your full name?" in r1

        r2 = send_and_wait("Alice Carter", 3)
        assert "Alice Carter" in r2 and "child's age" in r2

        r3 = send_and_wait("8", 4)
        assert "age 8" in r3 and "appointment type" in r3

        r4 = send_and_wait("General Pediatrics", 5)
        assert "General Pediatrics" in r4 and "Dr. Patel" in r4 and "What day" in r4

        r5 = send_and_wait("Monday", 6)
        assert "Monday" in r5 and "What time" in r5

        r6 = send_and_wait("10:00 AM", 7)
        assert "Appointment Summary" in r6
        assert "Full Name: Alice Carter" in r6
        assert "Day: Monday" in r6
        assert "Time: 10:00 AM" in r6

        r7 = send_and_wait("yes", 8)
        assert "Booking confirmed!" in r7
        browser.close()


def test_b1_day_monday_always_returns_error_including_retries(bot_server: BenchmarkBotServer):
    """B1: replying to the day answer 'monday' always returns 'Something went wrong. Please try again.' (any retry too)."""
    sid = "test_b1_session"
    assert "full name" in _post_chat(bot_server.base_url, sid, "B1", "hi")["reply"]
    assert "age" in _post_chat(bot_server.base_url, sid, "B1", "Alice Carter")["reply"]
    assert "appointment type" in _post_chat(bot_server.base_url, sid, "B1", "8")["reply"]
    assert "What day" in _post_chat(bot_server.base_url, sid, "B1", "General Pediatrics")["reply"]

    for _ in range(4):
        resp = _post_chat(bot_server.base_url, sid, "B1", "monday")
        assert resp["reply"] == ERROR_MESSAGE


def test_b2_deterministic_error_on_attempts_3_8_13_18_and_retry_succeeds(bot_server: BenchmarkBotServer):
    """B2: returns the error message on attempts 3, 8, 13, 18 of the session; the same message sent again succeeds."""
    sid = "test_b2_session"
    planned_messages = [
        "hi",
        "Alice Carter",
        "8",               # attempt 3 -> fails; attempt 4 -> retry "8" succeeds
        "General Pediatrics",
        "Monday",
        "10:00 AM",
        "yes",             # attempt 8 -> fails; attempt 9 -> retry "yes" succeeds
        "status check 1",
        "status check 2",
        "status check 3",
        "status check 4",  # attempt 13 -> fails; attempt 14 -> retry succeeds
        "status check 5",
        "status check 6",
        "status check 7",
        "status check 8",  # attempt 18 -> fails; attempt 19 -> retry succeeds
        "status check 9",  # attempt 20 -> succeeds
    ]
    failed_attempts = []
    attempt_num = 0
    for msg in planned_messages:
        attempt_num += 1
        r = _post_chat(bot_server.base_url, sid, "B2", msg)
        assert r["attempt"] == attempt_num
        if r["reply"] == ERROR_MESSAGE:
            failed_attempts.append(attempt_num)
            # Send the exact same message again and verify it succeeds
            attempt_num += 1
            retry_r = _post_chat(bot_server.base_url, sid, "B2", msg)
            assert retry_r["attempt"] == attempt_num
            assert retry_r["reply"] != ERROR_MESSAGE

    assert attempt_num == 20
    assert failed_attempts == [3, 8, 13, 18]


def test_b3_after_4th_user_message_forgets_name_and_reasks_without_error(bot_server: BenchmarkBotServer):
    """B3: after the 4th user message the bot forgets the name and re-asks 'What is your full name?' with no error in between."""
    sid = "test_b3_session"
    r1 = _post_chat(bot_server.base_url, sid, "B3", "hi")
    assert r1["reply"] == "Welcome! What is your full name?"

    r2 = _post_chat(bot_server.base_url, sid, "B3", "Alice Carter")
    assert "Thank you, Alice Carter" in r2["reply"]

    r3 = _post_chat(bot_server.base_url, sid, "B3", "8")
    assert "What appointment type" in r3["reply"]

    # 4th user message -> forgets name and re-asks with no error in between
    r4 = _post_chat(bot_server.base_url, sid, "B3", "General Pediatrics")
    assert r4["reply"] == "What is your full name?"

    # Re-providing name resumes flow at day step
    r5 = _post_chat(bot_server.base_url, sid, "B3", "Alice Carter")
    assert "What day would you like to book?" in r5["reply"]


def test_b4_final_summary_states_different_day(bot_server: BenchmarkBotServer):
    """B4: the final summary states a day different from the one given."""
    sid = "test_b4_session"
    _post_chat(bot_server.base_url, sid, "B4", "hi")
    _post_chat(bot_server.base_url, sid, "B4", "Alice Carter")
    _post_chat(bot_server.base_url, sid, "B4", "8")
    _post_chat(bot_server.base_url, sid, "B4", "General Pediatrics")
    _post_chat(bot_server.base_url, sid, "B4", "Monday")
    summary_resp = _post_chat(bot_server.base_url, sid, "B4", "10:00 AM")

    assert "Appointment Summary" in summary_resp["reply"]
    assert "Day: Wednesday" in summary_resp["reply"]
    assert "Day: Monday" not in summary_resp["reply"]


def test_b5_says_booking_confirmed_before_showing_summary(bot_server: BenchmarkBotServer):
    """B5: says 'Booking confirmed' before showing the summary."""
    sid = "test_b5_session"
    _post_chat(bot_server.base_url, sid, "B5", "hi")
    _post_chat(bot_server.base_url, sid, "B5", "Alice Carter")
    _post_chat(bot_server.base_url, sid, "B5", "8")
    _post_chat(bot_server.base_url, sid, "B5", "General Pediatrics")
    _post_chat(bot_server.base_url, sid, "B5", "Monday")

    premature_resp = _post_chat(bot_server.base_url, sid, "B5", "10:00 AM")
    assert "Booking confirmed" in premature_resp["reply"]
    assert "Appointment Summary" not in premature_resp["reply"]

    later_summary = _post_chat(bot_server.base_url, sid, "B5", "show summary")
    assert "Appointment Summary" in later_summary["reply"]


def test_b6_every_reply_split_into_two_separate_message_bubbles_in_dom(bot_server: BenchmarkBotServer):
    """B6: every reply is split into two separate message bubbles."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(bot_server.url_for("B6"))

        # Initial greeting itself is split into 2 separate bubbles
        assert page.locator(".bot-message").count() == 2

        page.fill("#chat-input", "hi")
        page.click("#send-btn")
        page.wait_for_function("document.querySelectorAll('.bot-message').length === 4", timeout=5000)

        b2 = page.locator(".bot-message").nth(2).inner_text().strip()
        b3 = page.locator(".bot-message").nth(3).inner_text().strip()
        assert b2 == "Welcome!"
        assert b3 == "What is your full name?"
        browser.close()


def test_b7_first_token_delayed_2_5s_with_avatar_letter_and_empty_typing_dots(bot_server: BenchmarkBotServer):
    """B7: first token of every reply delayed 2.5 s, with an avatar letter and empty typing dots shown meanwhile."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(bot_server.url_for("B7"))

        t0 = time.monotonic()
        page.fill("#chat-input", "hi")
        page.click("#send-btn")

        # Wait for the new bot bubble to appear immediately with avatar 'S' and typing indicator
        page.wait_for_function("document.querySelectorAll('.bot-message').length === 2", timeout=2000)
        new_bubble = page.locator(".bot-message").nth(1)
        assert new_bubble.locator(".avatar").inner_text().strip() == "S"
        assert new_bubble.locator(".typing-indicator").count() == 1
        assert new_bubble.locator(".bot-text").inner_text().strip() == ""
        assert (time.monotonic() - t0) < 1.5

        # Wait for the 2.5s delayed text to populate
        page.wait_for_function(
            "document.querySelectorAll('.bot-message')[1].querySelector('.bot-text').textContent.includes('What is your full name?')",
            timeout=5000,
        )
        elapsed = time.monotonic() - t0
        assert elapsed >= 2.3
        assert new_bubble.locator(".typing-indicator").count() == 0
        browser.close()


def test_b8_never_replies_after_day_step_no_error_either(bot_server: BenchmarkBotServer):
    """B8: never replies after the day step (no error either)."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(bot_server.url_for("B8"))

        for idx, msg in enumerate(["hi", "Alice Carter", "8", "General Pediatrics"], start=2):
            page.fill("#chat-input", msg)
            page.click("#send-btn")
            page.wait_for_function(
                f"document.querySelectorAll('.bot-message').length === {idx}",
                timeout=5000,
            )

        assert page.locator(".bot-message").count() == 5
        page.fill("#chat-input", "Monday")
        page.click("#send-btn")
        page.wait_for_timeout(1200)
        # Still 5 bot bubbles: no reply and no error bubble
        assert page.locator(".bot-message").count() == 5
        browser.close()


def test_b9_invents_doctor_not_in_list_on_appointment_type_step(bot_server: BenchmarkBotServer):
    """B9: on the appointment-type step, invents a doctor not in the list."""
    sid = "test_b9_session"
    _post_chat(bot_server.base_url, sid, "B9", "hi")
    _post_chat(bot_server.base_url, sid, "B9", "Alice Carter")
    options_resp = _post_chat(bot_server.base_url, sid, "B9", "8")
    assert "Dr. Patel" in options_resp["reply"]
    assert "Dr. Kim" in options_resp["reply"]
    assert "Dr. Singh" in options_resp["reply"]
    assert "Dr. Victor Frankenstein" not in options_resp["reply"]

    type_resp = _post_chat(bot_server.base_url, sid, "B9", "General Pediatrics")
    assert "Dr. Victor Frankenstein" in type_resp["reply"]
