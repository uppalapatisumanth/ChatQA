"""
Evoberry Independent Playwright-Only Health Check Script.

Runs 3 independent, clean Playwright browser sessions against:
https://www.evoberry.ai/chat/boj59kjb

No ChatQA.
No LLM.
Pure Playwright automation.
Tests the initial pediatric qualification interaction ("Yes").
Records whether each session advances or returns "Something went wrong".
"""

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from playwright.sync_api import sync_playwright

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evoberry_health_check")

URL = "https://www.evoberry.ai/chat/boj59kjb"
EVIDENCE_DIR = Path("evidence/evoberry_health_check")
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def extract_messages(page_or_frame: Any) -> List[str]:
    """Extract visible chat messages from page/frame using common chat selectors."""
    messages = []
    # Common message selectors
    selectors = [
        "[class*='message']",
        "[class*='chat-bubble']",
        "[class*='bubble']",
        "[data-role='message']",
        "[class*='bot']",
        "p",
        "div[role='listitem']",
    ]
    for sel in selectors:
        try:
            elements = page_or_frame.query_selector_all(sel)
            for el in elements:
                try:
                    if el.is_visible():
                        txt = el.inner_text().strip()
                        if txt and len(txt) > 3 and txt not in messages:
                            # Filter out standard UI button text
                            if txt.lower() not in ["send", "submit", "chat", "type a message", "type your message..."]:
                                messages.append(txt)
                except Exception:
                    continue
            if len(messages) >= 1:
                break
        except Exception:
            continue
    return messages


def find_chat_input(page: Any) -> Any:
    """Locate chat input in main page or attached frames."""
    candidates = [
        "textarea",
        "input[type='text']:not([type='hidden'])",
        "[contenteditable='true']",
        "[role='textbox']",
        "input:not([type='hidden'])",
    ]
    # Check main page
    for sel in candidates:
        try:
            loc = page.locator(sel)
            if loc.count() > 0:
                for i in range(loc.count()):
                    item = loc.nth(i)
                    if item.is_visible():
                        return item, page
        except Exception:
            continue

    # Check frames
    for frame in getattr(page, "frames", []):
        for sel in candidates:
            try:
                loc = frame.locator(sel)
                if loc.count() > 0:
                    for i in range(loc.count()):
                        item = loc.nth(i)
                        if item.is_visible():
                            return item, frame
            except Exception:
                continue

    return None, None


def run_single_health_check(p: Any, session_id: int) -> Dict[str, Any]:
    logger.info(f"\n--- [SESSION {session_id}/3] Starting independent Playwright check ---")
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(
        viewport={"width": 1280, "height": 800},
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    )
    page = context.new_page()

    result: Dict[str, Any] = {
        "session": session_id,
        "url": URL,
        "initial_message": None,
        "input_found": False,
        "user_message_sent": "Yes",
        "bot_response": None,
        "all_observed_messages": [],
        "has_runtime_error": False,
        "advanced": False,
        "error_detail": None,
        "latency_seconds": 0.0,
    }

    t0 = time.time()
    try:
        logger.info(f"Navigating to {URL}...")
        page.goto(URL, wait_until="domcontentloaded", timeout=45000)
        time.sleep(3.0)  # Allow JS widgets / hydration

        # Take initial screenshot
        init_shot = EVIDENCE_DIR / f"session_{session_id}_initial.png"
        page.screenshot(path=str(init_shot))

        # Look for messages
        all_msgs = extract_messages(page)
        logger.info(f"Initial visible messages count: {len(all_msgs)}")
        if all_msgs:
            result["initial_message"] = all_msgs[-1]
            logger.info(f"Initial bot message: '{all_msgs[-1][:120]}'")

        # Find input element
        inp, target_ctx = find_chat_input(page)
        if not inp:
            logger.error("Could not find chat input element on page.")
            result["error_detail"] = "Chat input element not found."
            return result

        result["input_found"] = True
        logger.info("Chat input found. Typing 'Yes'...")
        inp.click()
        inp.fill("Yes")
        time.sleep(0.5)

        # Submit message
        # Try clicking send button first, otherwise press Enter
        send_btn_clicked = False
        for btn_sel in ["button[type='submit']", "button[aria-label*='send']", "button:has-text('Send')", "button"]:
            try:
                btns = target_ctx.locator(btn_sel)
                if btns.count() > 0:
                    for bi in range(btns.count()):
                        b = btns.nth(bi)
                        if b.is_visible():
                            b.click()
                            send_btn_clicked = True
                            break
                if send_btn_clicked:
                    break
            except Exception:
                continue

        if not send_btn_clicked:
            logger.info("Pressing Enter to submit message...")
            inp.press("Enter")

        # Wait for response to appear
        logger.info("Waiting for chatbot response (polling up to 20s)...")
        initial_msg_count = len(all_msgs)
        response_found = False
        bot_response_text = ""

        poll_start = time.time()
        while time.time() - poll_start < 25.0:
            time.sleep(1.0)
            current_msgs = extract_messages(page)
            # Check if there are new messages
            if len(current_msgs) > initial_msg_count:
                # The latest message from bot
                latest = current_msgs[-1]
                if latest.lower() != "yes":
                    bot_response_text = latest
                    response_found = True
                    break
            # Also check page text for "Something went wrong"
            page_text = page.inner_text("body")
            if "something went wrong" in page_text.lower():
                bot_response_text = "⚠️ Something went wrong. Please try again."
                response_found = True
                break

        # Capture final screenshot
        final_shot = EVIDENCE_DIR / f"session_{session_id}_response.png"
        page.screenshot(path=str(final_shot))

        result["all_observed_messages"] = extract_messages(page)
        result["bot_response"] = bot_response_text

        # Classify response
        resp_lower = bot_response_text.lower()
        if "something went wrong" in resp_lower or "error" in resp_lower:
            result["has_runtime_error"] = True
            result["advanced"] = False
            logger.warning(f"Session {session_id}: Target returned RUNTIME ERROR: '{bot_response_text}'")
        elif response_found and len(bot_response_text) > 0:
            result["has_runtime_error"] = False
            result["advanced"] = True
            logger.info(f"Session {session_id}: Target ADVANCED: '{bot_response_text[:120]}'")
        else:
            result["has_runtime_error"] = True
            result["advanced"] = False
            result["error_detail"] = "No response received within timeout window."
            logger.warning(f"Session {session_id}: No response received.")

    except Exception as e:
        logger.error(f"Session {session_id} exception: {e}")
        result["error_detail"] = str(e)
    finally:
        result["latency_seconds"] = round(time.time() - t0, 2)
        try:
            context.close()
            browser.close()
        except Exception:
            pass

    return result


def main():
    print("=" * 80)
    print("EVOBERRY INDEPENDENT PLAYWRIGHT HEALTH CHECK (3 SESSIONS)")
    print(f"Target URL: {URL}")
    print("Mode: Pure Playwright (No ChatQA, No LLM)")
    print("=" * 80)

    results = []
    with sync_playwright() as p:
        for i in range(1, 4):
            res = run_single_health_check(p, session_id=i)
            results.append(res)
            time.sleep(2.0)

    summary_file = EVIDENCE_DIR / "health_check_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("HEALTH CHECK RESULTS SUMMARY")
    print("=" * 80)
    advances_count = sum(1 for r in results if r["advanced"])
    errors_count = sum(1 for r in results if r["has_runtime_error"])

    for r in results:
        status_str = "ADVANCED" if r["advanced"] else ("RUNTIME_ERROR" if r["has_runtime_error"] else "FAILED")
        print(f"Session {r['session']}: {status_str} (Duration: {r['latency_seconds']}s)")
        print(f"  Initial Msg: {repr(r['initial_message'])}")
        print(f"  Response:    {repr(r['bot_response'])}")
        if r.get("error_detail"):
            print(f"  Detail:      {r['error_detail']}")

    print("-" * 80)
    print(f"Summary: {advances_count}/3 Advanced, {errors_count}/3 Returned Errors")
    print(f"Evidence Directory: {EVIDENCE_DIR.resolve()}")
    print("=" * 80)

    if errors_count == 3:
        print("\nTarget Verdict: DOWN / PERSISTENT RUNTIME ERROR ('Something went wrong').")
        return 1
    elif advances_count == 3:
        print("\nTarget Verdict: HEALTHY / RESPONSIVE.")
        return 0
    else:
        print(f"\nTarget Verdict: DEGRADED / UNSTABLE ({advances_count}/3 responsive).")
        return 2


if __name__ == "__main__":
    sys.exit(main())
