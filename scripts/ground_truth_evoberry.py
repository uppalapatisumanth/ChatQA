"""
ground_truth_evoberry.py — Pure Playwright Ground Truth Script.

Rules:
- ZERO ChatQA observer logic (no PlaywrightAdapter observer scripts).
- Plain Playwright only.
- Opens Evoberry (https://www.evoberry.ai/chat/boj59kjb).
- Sends: "Ravi Kumar", "yes", "Ravi Kumar", "7".
- Waits 8s after each send, then captures:
  - Full chat container innerText
  - Screenshot
- Paces execution: 30s between turns, 60s between runs (prevents rate limiting).
- Compares against previous observer smoke results.
"""
import sys
import time
import json
import datetime
from pathlib import Path
from playwright.sync_api import sync_playwright

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

TARGET_URL = "https://www.evoberry.ai/chat/boj59kjb"
EVIDENCE_DIR = Path(__file__).resolve().parent.parent / "evidence" / "ground_truth"
TURNS_TO_SEND = ["Ravi Kumar", "yes", "Ravi Kumar", "7"]

# Previous observer smoke results for comparison
PREV_OBSERVER_RESULTS = {
    1: {
        1: {"sent": "Ravi Kumar", "reply": "", "status": "TIMEOUT"},
        2: {"sent": "yes", "reply": "⚠️ Something went wrong. Please try again.", "status": "BOT_ERROR_MESSAGE"},
        3: {"sent": "Ravi Kumar", "reply": "Great! Let’s get started. 1. Child’s full name (You’ve mentioned Ravi Kumar, is that corr", "status": "OK"},
        4: {"sent": "7", "reply": "⚠️ Something went wrong. Please try again.", "status": "BOT_ERROR_MESSAGE"},
    },
    2: {
        1: {"sent": "Ravi Kumar", "reply": "", "status": "TIMEOUT"},
        2: {"sent": "yes", "reply": "⚠️ Something went wrong. Please try again.", "status": "BOT_ERROR_MESSAGE"},
        3: {"sent": "Ravi Kumar", "reply": "⚠️ Something went wrong. Please try again.", "status": "BOT_ERROR_MESSAGE"},
        4: {"sent": "7", "reply": "⚠️ Something went wrong. Please try again.", "status": "BOT_ERROR_MESSAGE"},
    }
}


def now_ts() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run_ground_truth_session(playwright, run_idx: int) -> dict:
    run_dir = EVIDENCE_DIR / f"run_{run_idx}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}")
    print(f"  GROUND TRUTH RUN {run_idx} (PLAIN PLAYWRIGHT — NO OBSERVER LOGIC)")
    print(f"{'='*70}")

    browser = playwright.chromium.launch(headless=True)
    context = browser.new_context()
    page = context.new_page()

    results = []

    try:
        print(f"  Navigating to {TARGET_URL} ...")
        page.goto(TARGET_URL, wait_until="networkidle")
        print("  Waiting 6s for widget mount ...")
        time.sleep(6.0)

        # Baseline snapshot
        step_0_dir = run_dir / "step_0_initial"
        step_0_dir.mkdir(exist_ok=True)
        container_el = page.locator("div.pb-messages, div.pb-body, div.pb-layout").first
        init_text = container_el.inner_text() if container_el.count() > 0 else ""
        (step_0_dir / "container_inner_text.txt").write_text(init_text, encoding="utf-8")
        page.screenshot(path=str(step_0_dir / "screenshot.png"), full_page=True)
        print(f"  Initial chat text: {repr(init_text[:80])}")

        for turn_idx, text_to_send in enumerate(TURNS_TO_SEND, start=1):
            step_dir = run_dir / f"step_{turn_idx}_{text_to_send.replace(' ', '_')}"
            step_dir.mkdir(exist_ok=True)

            print(f"\n  [Turn {turn_idx}] Sending '{text_to_send}' ...")
            inp = page.locator("textarea.pb-input-field, textarea, input[type='text']").first
            inp.wait_for(state="visible", timeout=10000)
            inp.fill(text_to_send)

            # Click send or press Enter
            send_btn = page.locator("button.pb-send-btn").first
            if send_btn.count() > 0 and send_btn.is_visible() and not send_btn.is_disabled():
                send_btn.click()
            else:
                inp.press("Enter")

            # Wait 8s for bot response
            print("  Waiting 8s for response ...")
            time.sleep(8.0)

            # Capture full chat container innerText and screenshot
            container = page.locator("div.pb-messages, div.pb-body, div.pb-layout").first
            raw_inner_text = container.inner_text() if container.count() > 0 else ""
            html_content = page.content()

            (step_dir / "container_inner_text.txt").write_text(raw_inner_text, encoding="utf-8")
            (step_dir / "chat_container.html").write_text(html_content, encoding="utf-8")
            page.screenshot(path=str(step_dir / "screenshot.png"), full_page=True)

            # Analyze latest text lines from container
            lines = [l.strip() for l in raw_inner_text.splitlines() if l.strip()]

            prev_obs = PREV_OBSERVER_RESULTS.get(run_idx, {}).get(turn_idx, {})

            record = {
                "turn": turn_idx,
                "sent": text_to_send,
                "ground_truth_raw_text": raw_inner_text,
                "ground_truth_lines": lines,
                "prev_observer_reply": prev_obs.get("reply", ""),
                "prev_observer_status": prev_obs.get("status", ""),
                "timestamp": now_ts(),
            }
            (step_dir / "turn_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            results.append(record)

            print(f"  Turn {turn_idx} Ground Truth capture complete.")
            print(f"  Container line count: {len(lines)}")
            if lines:
                print(f"  Last 2 lines on page: {lines[-2:]}")

            # 30s delay between turns to avoid triggering Evoberry rate limits
            if turn_idx < len(TURNS_TO_SEND):
                print("  Waiting 30s before next turn to respect bot rate limits ...")
                time.sleep(30.0)

    finally:
        browser.close()

    summary = {
        "run": run_idx,
        "url": TARGET_URL,
        "turns": results,
        "timestamp": now_ts(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = []

    print("\n" + "="*70)
    print("STARTING EVOBERRY GROUND TRUTH SUITE (2 RUNS — ZERO OBSERVER LOGIC)")
    print("="*70)

    with sync_playwright() as playwright:
        for run_i in [1, 2]:
            run_summary = run_ground_truth_session(playwright, run_i)
            all_runs.append(run_summary)
            if run_i == 1:
                print("\n" + "="*70)
                print("  Waiting 60s between Run 1 and Run 2 to avoid bot rate limits ...")
                print("="*70)
                time.sleep(60.0)

    # Save combined report
    (EVIDENCE_DIR / "combined_ground_truth.json").write_text(
        json.dumps(all_runs, indent=2), encoding="utf-8"
    )

    # Print comparison table
    print("\n" + "="*70)
    print("GROUND TRUTH vs. OBSERVER SMOKE COMPARISON")
    print("="*70)

    for run_data in all_runs:
        r_num = run_data["run"]
        print(f"\n[RUN {r_num}]")
        print(f"{'Turn':<6} | {'Sent':<12} | {'Prev Observer Output':<40} | {'Ground Truth Page Output'}")
        print("-" * 110)
        for t in run_data["turns"]:
            t_num = t["turn"]
            s_msg = t["sent"]
            obs_out = f"[{t['prev_observer_status']}] {t['prev_observer_reply'][:30]}"
            # Find the bot response in ground truth lines (after sent text)
            gt_lines = t["ground_truth_lines"]
            gt_summary = " // ".join(gt_lines[-2:]) if len(gt_lines) >= 2 else (gt_lines[-1] if gt_lines else "EMPTY")
            print(f"{t_num:<6} | {s_msg:<12} | {obs_out:<40} | {gt_summary[:60]}")

    print("\n" + "="*70)
    print("GROUND TRUTH EXECUTION COMPLETE. ZERO GEMINI CALLS MADE.")
    print("="*70)


if __name__ == "__main__":
    main()
