"""
observer_smoke.py — NO-LLM PlaywrightAdapter observer smoke test.

Opens https://www.evoberry.ai/chat/boj59kjb with PlaywrightAdapter.
Executes 4 turns per run:
  Turn 1: "Ravi Kumar"
  Turn 2: "yes"
  Turn 3: "Ravi Kumar"
  Turn 4: "7"

Validations:
  - Observer uses universal DOM attribution (learned signature + DOM order rule).
  - A bot reply must NEVER equal the sent text (echo check).
  - Dedupes nested matches (one message counts once). Shows before/after bot counts.
  - Auto-waits up to 30s for real bot reply without LLM calls.
  - Run twice (Run 1 and Run 2).
  - Saves messages JSON and screenshots to evidence/observer_smoke/run_N/step_M/.

ZERO LLM calls. ZERO Gemini calls. Pure Playwright DOM observation.

Usage:
    python scripts/observer_smoke.py
"""
import sys
import time
import json
import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure project root is on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent


TARGET_URL = "https://www.evoberry.ai/chat/boj59kjb"
EVIDENCE_DIR = PROJECT_ROOT / "evidence" / "observer_smoke"
TURNS_TO_SEND = ["Ravi Kumar", "yes", "Ravi Kumar", "7"]
INITIAL_LOAD_WAIT_S = 6.0
OBSERVE_TIMEOUT_S = 30.0


def now_ts() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run_smoke_session(run_idx: int) -> dict:
    """Executes a 4-turn smoke run against live Evoberry."""
    run_dir = EVIDENCE_DIR / f"run_{run_idx}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}")
    print(f"  SMOKE RUN {run_idx}: 4-TURN OBSERVER ATTRIBUTION TEST")
    print(f"{'='*70}")

    adapter = PlaywrightAdapter()
    adapter._evidence_dir = str(run_dir)
    adapter.start(headless=True)

    results = []

    try:
        print(f"  [1/4] Navigating to {TARGET_URL} ...")
        adapter.navigate(TARGET_URL)
        print(f"  Waiting {INITIAL_LOAD_WAIT_S}s for chat widget to mount ...")
        time.sleep(INITIAL_LOAD_WAIT_S)

        # Step 0: Record initial greeting / baseline
        step_0_dir = run_dir / "step_0_initial"
        step_0_dir.mkdir(exist_ok=True)

        eval_init = adapter.page.evaluate(
            adapter._STREAMING_OBSERVER_SCRIPT,
            {
                "botSelector": adapter.bot_message_selector,
                "chatContainerSelector": adapter.chat_container_selector,
            }
        )
        init_raw = eval_init.get("rawCandidateCount", 0)
        init_deduped = eval_init.get("dedupedBotCount", 0)
        init_text = eval_init.get("latestText", "")

        print(f"  Baseline: {init_raw} raw candidates -> {init_deduped} deduped bot messages")
        print(f"  Initial bot greeting: \"{init_text[:80]}\"")

        dom_html = adapter.get_dom_snapshot()
        (step_0_dir / "chat_container.html").write_text(dom_html, encoding="utf-8")
        adapter.page.screenshot(path=str(step_0_dir / "screenshot.png"), full_page=True)
        (step_0_dir / "messages.json").write_text(
            json.dumps({
                "step": 0,
                "raw_candidate_count": init_raw,
                "deduped_bot_count": init_deduped,
                "initial_text": init_text,
                "timestamp": now_ts(),
            }, indent=2),
            encoding="utf-8"
        )

        for turn_idx, sent_msg in enumerate(TURNS_TO_SEND, start=1):
            print(f"\n  --- Turn {turn_idx}: Sending '{sent_msg}' ---")
            step_dir = run_dir / f"step_{turn_idx}_{sent_msg.replace(' ', '_')}"
            step_dir.mkdir(exist_ok=True)

            adapter.page.screenshot(path=str(step_dir / "before_send.png"), full_page=True)

            # Send message via PlaywrightAdapter (snapshots pre-send DOM, fills, clicks/enters, learns user bubble signature)
            t_send_0 = time.time()
            adapter.send_message(sent_msg)
            send_elapsed = time.time() - t_send_0

            adapter.page.screenshot(path=str(step_dir / "after_send.png"), full_page=True)

            # Observe response with auto-wait (~30s, zero LLM calls)
            print(f"  Auto-waiting up to {OBSERVE_TIMEOUT_S}s for bot reply ...")
            t_obs_0 = time.time()
            obs_result = adapter.observe_response(timeout_seconds=OBSERVE_TIMEOUT_S)
            obs_elapsed = time.time() - t_obs_0

            bot_reply = obs_result.text or ""
            is_timeout = obs_result.timed_out

            # Inspect observer candidate counts
            eval_data = adapter.page.evaluate(
                adapter._STREAMING_OBSERVER_SCRIPT,
                {
                    "botSelector": adapter.bot_message_selector,
                    "chatContainerSelector": adapter.chat_container_selector,
                }
            )
            raw_cands = eval_data.get("rawCandidateCount", 0)
            deduped_bots = eval_data.get("dedupedBotCount", 0)

            # Turn Classification: OK / BOT_ERROR_MESSAGE / TIMEOUT / ECHO
            norm_sent = " ".join(sent_msg.lower().strip().split())
            norm_reply = " ".join(bot_reply.lower().strip().split())
            is_echo = (norm_sent == norm_reply) if bot_reply else False

            if is_echo:
                turn_class = "ECHO"
            elif is_timeout or not bot_reply:
                turn_class = "TIMEOUT"
            elif AutonomousQAAgent.is_bot_error_message(bot_reply):
                turn_class = "BOT_ERROR_MESSAGE"
            else:
                turn_class = "OK"

            print(f"  sent -> reply: '{sent_msg}' -> '{bot_reply[:100]}'")
            print(f"  Bot counts: {raw_cands} raw candidates -> {deduped_bots} deduped bot messages (one message counts once)")
            print(f"  Classification: {turn_class} (in {obs_elapsed:.2f}s)")

            # Capture step evidence immediately
            container_html = adapter.get_dom_snapshot()
            (step_dir / "chat_container.html").write_text(container_html, encoding="utf-8")
            adapter.page.screenshot(path=str(step_dir / "final.png"), full_page=True)

            step_record = {
                "turn": turn_idx,
                "sent": sent_msg,
                "reply": bot_reply,
                "is_echo": is_echo,
                "status": turn_class,
                "classification": turn_class,
                "raw_candidate_count": raw_cands,
                "deduped_bot_count": deduped_bots,
                "send_elapsed_s": round(send_elapsed, 2),
                "observe_elapsed_s": round(obs_elapsed, 2),
                "timestamp": now_ts(),
            }
            (step_dir / "messages.json").write_text(json.dumps(step_record, indent=2), encoding="utf-8")
            results.append(step_record)

            time.sleep(1.0)

    finally:
        adapter.stop()

    turn_classes = [s["classification"] for s in results]
    ok_count = turn_classes.count("OK")
    error_count = turn_classes.count("BOT_ERROR_MESSAGE")
    timeout_count = turn_classes.count("TIMEOUT")
    echo_count = turn_classes.count("ECHO")
    run_passed = (ok_count == len(TURNS_TO_SEND))

    run_summary = {
        "run": run_idx,
        "url": TARGET_URL,
        "verdict": "PASS" if run_passed else "FAIL",
        "turns_executed": len(results),
        "class_counts": {
            "OK": ok_count,
            "BOT_ERROR_MESSAGE": error_count,
            "TIMEOUT": timeout_count,
            "ECHO": echo_count,
        },
        "results": results,
        "timestamp": now_ts(),
    }
    (run_dir / "summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    return run_summary


def main():
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = []

    print("\n" + "="*70)
    print("STARTING 4-TURN OBSERVER ATTRIBUTION SMOKE SUITE (2 RUNS)")
    print("="*70)

    for run_i in [1, 2]:
        summary = run_smoke_session(run_i)
        all_runs.append(summary)
        if run_i == 1:
            print("\n  Pausing 4s before Run 2 ...")
            time.sleep(4.0)

    # Save combined report
    combined_path = EVIDENCE_DIR / "combined_summary.json"
    combined_path.write_text(json.dumps(all_runs, indent=2), encoding="utf-8")

    # Output honest formatted report
    print("\n" + "="*70)
    print("4-TURN SMOKE OUTPUT REPORT (REAL EVOBERRY)")
    print("="*70)
    total_turns = sum(r["turns_executed"] for r in all_runs)
    total_ok = sum(r["class_counts"]["OK"] for r in all_runs)
    total_bot_error = sum(r["class_counts"]["BOT_ERROR_MESSAGE"] for r in all_runs)
    total_timeout = sum(r["class_counts"]["TIMEOUT"] for r in all_runs)
    total_echo = sum(r["class_counts"]["ECHO"] for r in all_runs)

    for r in all_runs:
        print(f"\n[RUN {r['run']}] Verdict: {r['verdict']} | Counts: {r['class_counts']}")
        for step in r["results"]:
            sent = step["sent"]
            reply = step["reply"]
            raw_c = step["raw_candidate_count"]
            dedup_c = step["deduped_bot_count"]
            cls = step["classification"]
            print(f"  sent -> reply: \"{sent}\" -> \"{reply[:90]}\"")
            print(f"    counts: {raw_c} raw candidates -> {dedup_c} deduped bot messages | classification: {cls}")

    overall_verdict = "PASS" if all(r["verdict"] == "PASS" for r in all_runs) else "FAIL"
    print("\n" + "-"*70)
    print(f"OVERALL SMOKE VERDICT: {overall_verdict}")
    print(f"Total turns: {total_turns} | OK: {total_ok} | BOT_ERROR_MESSAGE: {total_bot_error} | TIMEOUT: {total_timeout} | ECHO: {total_echo}")
    if overall_verdict != "PASS":
        print("NOTE: Smoke run did NOT claim success because one or more turns encountered errors/timeouts.")
    else:
        print("All turns completed successfully with genuine bot responses.")
    print("Zero Gemini / LLM calls were made.")
    print("-" * 70)


if __name__ == "__main__":
    main()
