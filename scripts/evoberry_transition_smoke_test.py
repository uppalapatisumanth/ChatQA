"""
Evoberry Focused Transition Smoke Test (Pure Playwright).

Tests the exact two-turn transition:
  Turn 1: Send "Ravi Kumar" -> verify response contains child-qualification question.
  Turn 2: Send "Yes" -> wait up to 20s, record whether target advances or returns "Something went wrong".

Zero ChatQA. Zero LLM (No Ollama, No Gemini, No MockProvider).
3 independent, clean browser sessions.
"""

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from playwright.sync_api import sync_playwright

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evoberry_transition_test")

URL = "https://www.evoberry.ai/chat/boj59kjb"
EVIDENCE_DIR = Path("evidence/evoberry_transition_smoke_test")
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def extract_messages(page_or_frame: Any) -> List[str]:
    """Extract visible chat messages from page/frame."""
    messages = []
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
    """Locate chat input in main page or frames."""
    candidates = [
        "textarea",
        "input[type='text']:not([type='hidden'])",
        "[contenteditable='true']",
        "[role='textbox']",
        "input:not([type='hidden'])",
    ]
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


def send_message(page: Any, text: str) -> bool:
    """Type text into input and submit."""
    inp, target_ctx = find_chat_input(page)
    if not inp:
        logger.error("Could not find input element to send message.")
        return False

    inp.click()
    inp.fill(text)
    time.sleep(0.5)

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
        inp.press("Enter")

    return True


def wait_for_new_bot_response(page: Any, prev_count: int, timeout_s: float = 20.0) -> Optional[str]:
    """Poll up to timeout_s for a new bot response message."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(1.0)
        msgs = extract_messages(page)
        # Check body text for runtime error
        try:
            body_text = page.inner_text("body")
            if "something went wrong" in body_text.lower():
                return "⚠️ Something went wrong. Please try again."
        except Exception:
            pass

        if len(msgs) > prev_count:
            latest = msgs[-1]
            if latest.lower() not in ["ravi kumar", "yes"]:
                return latest

    return None


def run_single_session(p: Any, session_id: int) -> Dict[str, Any]:
    logger.info(f"\n{'='*70}\n[SESSION {session_id}/3] Starting focused transition smoke test\n{'='*70}")
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(
        viewport={"width": 1280, "height": 800},
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    )
    page = context.new_page()

    network_errors: List[str] = []
    api_responses: List[Dict[str, Any]] = []

    def on_request_failed(request: Any):
        network_errors.append(f"FAILED: {request.method} {request.url} - {request.failure}")

    def on_response(response: Any):
        if response.status >= 400:
            network_errors.append(f"HTTP_{response.status}: {response.request.method} {response.url}")
        if "api" in response.url.lower() or "chat" in response.url.lower():
            try:
                api_responses.append({"url": response.url, "status": response.status})
            except Exception:
                pass

    page.on("requestfailed", on_request_failed)
    page.on("response", on_response)

    res: Dict[str, Any] = {
        "session_id": session_id,
        "initial_greeting": None,
        "turn1_sent": "Ravi Kumar",
        "turn1_response": None,
        "turn1_has_child_qualification": False,
        "turn1_latency_s": 0.0,
        "turn2_sent": "Yes",
        "turn2_response": None,
        "turn2_has_runtime_error": False,
        "turn2_advanced": False,
        "turn2_latency_s": 0.0,
        "network_errors": network_errors,
        "overall_pass": False,
        "total_duration_s": 0.0,
    }

    t_start = time.time()
    try:
        # Step 1: Open fresh session & verify greeting
        logger.info(f"Navigating to {URL}...")
        page.goto(URL, wait_until="domcontentloaded", timeout=45000)
        time.sleep(3.0)

        page.screenshot(path=str(EVIDENCE_DIR / f"session_{session_id}_01_initial.png"))
        initial_msgs = extract_messages(page)
        if initial_msgs:
            res["initial_greeting"] = initial_msgs[-1]
            logger.info(f"Initial Greeting: '{initial_msgs[-1]}'")
        else:
            logger.warning("No initial greeting detected.")

        # Step 2: Send "Ravi Kumar"
        logger.info("Sending Turn 1: 'Ravi Kumar'...")
        t_turn1 = time.time()
        prev_count = len(initial_msgs)
        if not send_message(page, "Ravi Kumar"):
            logger.error("Failed to type/send 'Ravi Kumar'.")
            return res

        resp1 = wait_for_new_bot_response(page, prev_count, timeout_s=20.0)
        res["turn1_latency_s"] = round(time.time() - t_turn1, 2)
        res["turn1_response"] = resp1
        page.screenshot(path=str(EVIDENCE_DIR / f"session_{session_id}_02_turn1_response.png"))

        logger.info(f"Turn 1 Response ({res['turn1_latency_s']}s): '{resp1}'")

        if resp1 and "child" in resp1.lower():
            res["turn1_has_child_qualification"] = True
            logger.info("Verified child-qualification question present in Turn 1 response.")
        else:
            logger.warning(f"Child qualification NOT detected in Turn 1 response: '{resp1}'")

        # Step 3: Send "Yes"
        logger.info("Sending Turn 2: 'Yes'...")
        t_turn2 = time.time()
        msgs_before_yes = extract_messages(page)
        prev_count_yes = len(msgs_before_yes)
        if not send_message(page, "Yes"):
            logger.error("Failed to type/send 'Yes'.")
            return res

        resp2 = wait_for_new_bot_response(page, prev_count_yes, timeout_s=20.0)
        res["turn2_latency_s"] = round(time.time() - t_turn2, 2)
        res["turn2_response"] = resp2
        page.screenshot(path=str(EVIDENCE_DIR / f"session_{session_id}_03_turn2_response.png"))

        logger.info(f"Turn 2 Response ({res['turn2_latency_s']}s): '{resp2}'")

        if resp2:
            resp2_lower = resp2.lower()
            if "something went wrong" in resp2_lower:
                res["turn2_has_runtime_error"] = True
                res["turn2_advanced"] = False
                logger.error("Turn 2: TARGET RETURNED RUNTIME ERROR ('Something went wrong').")
            else:
                res["turn2_has_runtime_error"] = False
                res["turn2_advanced"] = True
                logger.info(f"Turn 2: TARGET ADVANCED SUCCESSFULLY to: '{resp2}'")
        else:
            res["turn2_has_runtime_error"] = True
            res["turn2_advanced"] = False
            logger.warning("Turn 2: No response received within 20s timeout.")

        if res["turn1_has_child_qualification"] and res["turn2_advanced"] and not res["turn2_has_runtime_error"]:
            res["overall_pass"] = True

    except Exception as e:
        logger.error(f"Session {session_id} exception: {e}")
        network_errors.append(f"EXCEPTION: {str(e)}")
    finally:
        res["total_duration_s"] = round(time.time() - t_start, 2)
        try:
            context.close()
            browser.close()
        except Exception:
            pass

    return res


def main():
    print("=" * 80)
    print("EVOBERRY FOCUSED TRANSITION SMOKE TEST (PURE PLAYWRIGHT)")
    print(f"Target: {URL}")
    print("Flow: Initial -> Send 'Ravi Kumar' -> Verify child question -> Send 'Yes' -> Check response")
    print("Engine: Pure Playwright (0 LLM, 0 ChatQA, 0 MockProvider)")
    print("=" * 80)

    results = []
    with sync_playwright() as p:
        for i in range(1, 4):
            r = run_single_session(p, session_id=i)
            results.append(r)
            time.sleep(2.0)

    summary_file = EVIDENCE_DIR / "transition_smoke_test_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("FOCUSED TRANSITION SMOKE TEST SUMMARY")
    print("=" * 80)

    passes = sum(1 for r in results if r["overall_pass"])
    runtime_errors = sum(1 for r in results if r["turn2_has_runtime_error"])

    for r in results:
        status_str = "PASS (ADVANCED)" if r["overall_pass"] else ("RUNTIME_ERROR" if r["turn2_has_runtime_error"] else "FAIL")
        print(f"Session {r['session_id']}: {status_str} ({r['total_duration_s']}s)")
        print(f"  Greeting:       {repr(r['initial_greeting'])}")
        print(f"  Turn 1 Sent:    {repr(r['turn1_sent'])}")
        print(f"  Turn 1 Resp:    {repr(r['turn1_response'])} (Child qual detected: {r['turn1_has_child_qualification']})")
        print(f"  Turn 2 Sent:    {repr(r['turn2_sent'])}")
        print(f"  Turn 2 Resp:    {repr(r['turn2_response'])} (Runtime error: {r['turn2_has_runtime_error']})")
        if r["network_errors"]:
            print(f"  Network Errors: {r['network_errors']}")

    print("-" * 80)
    print(f"Result: {passes}/3 Sessions Passed | {runtime_errors}/3 Encountered 'Something went wrong'")
    print(f"Evidence Directory: {EVIDENCE_DIR.resolve()}")
    print("=" * 80)

    return 0 if passes == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
