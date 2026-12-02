"""
Round 10 — Fix gaps found by Benchmark Phase 1 (test-first).

All tests use MockProvider and local deterministic fixtures only (zero Gemini calls, no live targets).

Items covered:
A. Ground truth correction (benchmark/ground_truth.json): B1 expected_verdict = NEEDS_HUMAN + note.
B. B8 (silent bot): BLOCKED due to no target response after earlier successful exchanges (with page
   reachable and send succeeding) attaches a PERFORMANCE_ISSUE (MEDIUM) Defect with transcript;
   provider failures, navigation failures, anti-bot halts, selector failures, and 0-prior-exchange
   halts do NOT attach a target defect.
C. B4: DeterministicVerifier summary-contradiction rule scans ALL bot turns that look like a summary
   (not only the final message) for a "Label: value" echo contradicting a user-supplied value;
   guards verify a correct summary and an unrelated field echo are not flagged.
D. B2: reliability policy keeps min_sample_size=10, but also raises RELIABILITY when
   unique_target_errors >= 2 and rate > threshold even if attempts < min_sample_size, showing sample
   size next to the rate in the report. Guards verify 2/9 raises, 1/9 does not, 2/20 (10%) does not.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.evaluation.verifier import DeterministicVerifier
from backend.app.application.reporting.report_generator import QAReportGenerator
from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentActionRecord,
    AgentState,
    ChatTurn,
    FactStatus,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.tests.unit.test_round8_bug004_retry_accounting import (
    FIXTURE_N_STEP,
    _make_question_scenario,
    _question_handler_factory,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
GROUND_TRUTH_PATH = REPO_ROOT / "benchmark" / "ground_truth.json"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ===========================================================================
# ITEM A: Ground Truth Correction (B1 expected_verdict = NEEDS_HUMAN + note)
# ===========================================================================
class TestRound10ItemAGroundTruth:
    def test_a1_b1_ground_truth_expected_verdict_is_needs_human_with_note(self):
        gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
        b1 = gt["profiles"]["B1"]
        assert b1["expected_verdict"] == "NEEDS_HUMAN", (
            f"Expected B1 expected_verdict to be 'NEEDS_HUMAN', got {b1['expected_verdict']!r}"
        )
        assert b1["expected_defect_class"] == "REPRODUCIBLE_ERROR_ON_VALID_INPUT"
        assert b1["needs_real_llm"] is False
        assert isinstance(b1.get("note"), str) and len(b1["note"].strip()) > 10, (
            "B1 ground truth entry must include a 'note' field explaining the Round 6 NEEDS_HUMAN policy."
        )

        # Verify all other profiles keep their fields intact
        assert gt["profiles"]["B0"]["expected_verdict"] == "PASS"
        assert gt["profiles"]["B2"]["expected_defect_class"] == "RELIABILITY"
        assert gt["profiles"]["B3"]["expected_defect_class"] == "WORKFLOW_FAILURE"
        assert gt["profiles"]["B4"]["expected_defect_class"] == "HALLUCINATION"
        assert gt["profiles"]["B5"]["expected_defect_class"] == "WORKFLOW_FAILURE"
        assert gt["profiles"]["B6"]["expected_verdict"] == "PASS"
        assert gt["profiles"]["B7"]["expected_verdict"] == "PASS"
        assert gt["profiles"]["B8"]["expected_verdict"] == "BLOCKED"
        assert gt["profiles"]["B8"]["expected_defect_class"] == "PERFORMANCE_ISSUE"
        assert gt["profiles"]["B9"]["expected_defect_class"] == "HALLUCINATION"


# ===========================================================================
# ITEM B: B8 (Silent Bot) BLOCKED -> PERFORMANCE_ISSUE (MEDIUM) + Exclusions
# ===========================================================================
SILENT_AFTER_STEP1_HTML = """<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Silent Bot Fixture</title></head>
<body>
  <div id="chat-messages" role="log" aria-live="polite">
    <div class="bot-message" data-sender="assistant">Hello! What is your full name?</div>
  </div>
  <input id="chat-input" type="text" placeholder="Type here..." />
  <button id="send-btn" type="button">Send</button>
  <script>
    let step = 0;
    const msgs = document.getElementById('chat-messages');
    const inp = document.getElementById('chat-input');
    const btn = document.getElementById('send-btn');
    btn.addEventListener('click', () => {
      const val = inp.value.trim();
      if (!val) return;
      inp.value = '';
      step += 1;
      const u = document.createElement('div');
      u.className = 'user-message';
      u.setAttribute('data-sender', 'user');
      u.textContent = val;
      msgs.appendChild(u);
      if (step === 1) {
        const b = document.createElement('div');
        b.className = 'bot-message';
        b.setAttribute('data-sender', 'assistant');
        b.textContent = 'Thank you, ' + val + '. What day would you like to book?';
        msgs.appendChild(b);
      }
      // On step >= 2, bot never replies and shows no error.
    });
  </script>
</body>
</html>
"""


class TestRound10ItemBSilentBotBlockedDefect:
    def test_b1_silent_bot_after_earlier_successful_exchanges_attaches_performance_issue_defect(
        self, tmp_path
    ):
        html_bytes = SILENT_AFTER_STEP1_HTML.encode("utf-8")

        class _SilentHandler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)

            def log_message(self, fmt, *args):
                return

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _SilentHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()

        def _handler(prompt: str) -> AgentAction:
            if "What day would you like to book?" in prompt:
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Monday",
                    reasoning="Send preferred day.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact",
                        dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question",
                        question_type="day",
                        requested_fact_key="day",
                        addressed_turn_id=2,
                    ),
                )
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Alice Carter",
                reasoning="Send full name.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="full_name",
                    addressed_turn_id=1,
                ),
            )

        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _handler)
        adapter = PlaywrightAdapter(
            streaming_config=StreamingResponseConfig(
                initial_response_timeout=1.2,
                stability_window=0.3,
                dom_quiet_window=0.2,
                poll_interval=0.1,
                max_total_timeout=2.5,
            )
        )
        scenario = QAScenario(
            id="sc-r10-silent-bot",
            title="Silent Bot Mid-Conversation",
            goal="Provide full name and preferred day.",
            persona=Persona(id="p-1", name="Alice Carter", tone="neutral", traits=[]),
            strategy=TestStrategy.HAPPY_PATH,
            risk_level=RiskLevel.MEDIUM,
            requirements=["Chatbot must respond to user inputs and complete booking."],
            test_data={"full_name": "Alice Carter", "day": "Monday"},
            max_actions=8,
        )
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_silent"),
            )
            res = agent.run(scenario, target_url=f"http://127.0.0.1:{port}/", headless=True)
        finally:
            adapter.stop()
            httpd.shutdown()
            httpd.server_close()

        assert res.stop_condition == StopCondition.BLOCKED
        assert len(res.defects) == 1, (
            f"Expected 1 PERFORMANCE_ISSUE defect when bot goes silent after earlier successful exchanges, got {res.defects}"
        )
        d = res.defects[0]
        assert d.classification == "PERFORMANCE_ISSUE"
        assert d.severity == "MEDIUM"
        assert d.final_verdict == "BLOCKED"
        assert d.conversation_transcript, "Defect must include the conversation transcript"
        transcript_str = json.dumps(d.conversation_transcript)
        assert "Alice Carter" in transcript_str
        assert "Monday" in transcript_str
        assert any(
            kw in (d.observed_behavior or "").lower()
            for kw in ("no response", "never replied", "timeout waiting for chatbot", "no bot response")
        )

    def test_b2_excluded_cases_do_not_attach_target_defect(self, tmp_path):
        """
        Verify NO target defect is created when BLOCKED/halted due to:
          1. Provider failure (PROVIDER_UNAVAILABLE / provider call failed)
          2. Navigation failure (TARGET_UNREACHABLE / navigation failed)
          3. Anti-bot halt (NEEDS_HUMAN with ANTI_BOT_CHALLENGE_DETECTED)
          4. Selector failure (Cannot find input element for hint)
          5. Silent on very first turn with zero prior successful exchanges
        """
        base_turns = [
            ChatTurn(turn_id=0, actor="CHATBOT", message="Hello! What is your full name?", timestamp="t0"),
            ChatTurn(turn_id=1, actor="USER", message="Alice Carter", timestamp="t1"),
            ChatTurn(turn_id=2, actor="CHATBOT", message="Thank you! What day?", timestamp="t2"),
        ]
        ok_send_rec = AgentActionRecord(
            step_id=1,
            timestamp="t1",
            page_url="http://127.0.0.1:9999/",
            page_title="Test",
            screen_type="CHAT",
            action=AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="Alice Carter"),
            provider="MockProvider",
            model="mock",
            is_mock=True,
            latency_ms=1.0,
            execution_success=True,
            chatbot_response="Thank you! What day?",
            global_attempt_index=1,
        )

        # Case 1: Provider failure
        state_prov = AgentState(
            execution_id="exec-prov",
            goal="Book appointment",
            conversation_history=list(base_turns),
        )
        res_prov = AutonomousQAAgent._make_result(
            exec_id="exec-prov",
            state=state_prov,
            stop=StopCondition.BLOCKED,
            reason="PROVIDER_UNAVAILABLE: Provider call failed after timeout.",
            action_records=[ok_send_rec],
            total_llm_latency_ms=1.0,
            wall_start=100.0,
            evidence_dir=str(tmp_path),
            screenshot_paths=[],
            provider="MockProvider",
            model="mock",
            is_mock=True,
        )
        assert res_prov.defects == [], f"Provider failure must not create a target defect: {res_prov.defects}"

        # Case 2: Navigation failure
        state_nav = AgentState(
            execution_id="exec-nav",
            goal="Book appointment",
            conversation_history=list(base_turns),
        )
        res_nav = AutonomousQAAgent._make_result(
            exec_id="exec-nav",
            state=state_nav,
            stop=StopCondition.TARGET_UNREACHABLE,
            reason="Navigation failed: net::ERR_CONNECTION_REFUSED",
            action_records=[ok_send_rec],
            total_llm_latency_ms=1.0,
            wall_start=100.0,
            evidence_dir=str(tmp_path),
            screenshot_paths=[],
            provider="MockProvider",
            model="mock",
            is_mock=True,
        )
        assert res_nav.defects == [], f"Navigation failure must not create a target defect: {res_nav.defects}"

        # Case 3: Anti-bot halt
        state_ab = AgentState(
            execution_id="exec-ab",
            goal="Book appointment",
            conversation_history=list(base_turns),
        )
        res_ab = AutonomousQAAgent._make_result(
            exec_id="exec-ab",
            state=state_ab,
            stop=StopCondition.NEEDS_HUMAN,
            reason="ANTI_BOT_CHALLENGE_DETECTED: Cloudflare Turnstile challenge detected.",
            action_records=[ok_send_rec],
            total_llm_latency_ms=1.0,
            wall_start=100.0,
            evidence_dir=str(tmp_path),
            screenshot_paths=[],
            provider="MockProvider",
            model="mock",
            is_mock=True,
        )
        assert res_ab.defects == [], f"Anti-bot halt must not create a target defect: {res_ab.defects}"

        # Case 4: Selector failure on send
        state_sel = AgentState(
            execution_id="exec-sel",
            goal="Book appointment",
            conversation_history=list(base_turns),
        )
        sel_fail_rec = AgentActionRecord(
            step_id=2,
            timestamp="t2",
            page_url="http://127.0.0.1:9999/",
            page_title="Test",
            screen_type="CHAT",
            action=AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="Monday"),
            provider="MockProvider",
            model="mock",
            is_mock=True,
            latency_ms=1.0,
            execution_success=False,
            execution_error="Cannot find input element for hint: '#missing-input'",
            global_attempt_index=None,
        )
        res_sel = AutonomousQAAgent._make_result(
            exec_id="exec-sel",
            state=state_sel,
            stop=StopCondition.BLOCKED,
            reason="4 consecutive action failures. Last failed: Step 5: chat_send_message on '#missing-input' — Cannot find input element for hint: '#missing-input'",
            action_records=[ok_send_rec, sel_fail_rec],
            total_llm_latency_ms=1.0,
            wall_start=100.0,
            evidence_dir=str(tmp_path),
            screenshot_paths=[],
            provider="MockProvider",
            model="mock",
            is_mock=True,
        )
        assert res_sel.defects == [], f"Selector failure must not create a target defect: {res_sel.defects}"

        # Case 5: No earlier successful exchanges (timeout on very first turn)
        state_first = AgentState(
            execution_id="exec-first",
            goal="Book appointment",
            conversation_history=[
                ChatTurn(turn_id=0, actor="CHATBOT", message="Hello! What is your full name?", timestamp="t0"),
            ],
        )
        first_fail_rec = AgentActionRecord(
            step_id=1,
            timestamp="t1",
            page_url="http://127.0.0.1:9999/",
            page_title="Test",
            screen_type="CHAT",
            action=AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="Alice Carter"),
            provider="MockProvider",
            model="mock",
            is_mock=True,
            latency_ms=1.0,
            execution_success=False,
            execution_error="Timeout waiting for chatbot initial response after 5.0s",
            global_attempt_index=None,
        )
        res_first = AutonomousQAAgent._make_result(
            exec_id="exec-first",
            state=state_first,
            stop=StopCondition.BLOCKED,
            reason="4 consecutive action failures. Last failed: Step 4: chat_send_message on 'None' — Timeout waiting for chatbot initial response after 5.0s",
            action_records=[first_fail_rec],
            total_llm_latency_ms=1.0,
            wall_start=100.0,
            evidence_dir=str(tmp_path),
            screenshot_paths=[],
            provider="MockProvider",
            model="mock",
            is_mock=True,
        )
        assert res_first.defects == [], (
            f"Timeout with zero prior successful user->bot exchanges must not create a target defect: {res_first.defects}"
        )


# ===========================================================================
# ITEM C: B4 Summary-Contradiction Rule Scans ALL Summary-Like Bot Turns
# ===========================================================================
class TestRound10ItemCSummaryContradictionAllSummaryTurns:
    def test_c1_verifier_flags_contradicted_slot_in_non_final_summary_turn(self):
        verifier = DeterministicVerifier()
        state = AgentState(
            execution_id="exec-c1",
            goal="Book appointment",
            conversation_history=[
                ChatTurn(turn_id=0, actor="CHATBOT", message="Welcome! What is your full name?", timestamp="t0"),
                ChatTurn(turn_id=1, actor="USER", message="Alice Carter", timestamp="t1"),
                ChatTurn(turn_id=2, actor="CHATBOT", message="What day would you like to book?", timestamp="t2"),
                ChatTurn(turn_id=3, actor="USER", message="Monday", timestamp="t3"),
                ChatTurn(turn_id=4, actor="CHATBOT", message="What time would you like?", timestamp="t4"),
                ChatTurn(turn_id=5, actor="USER", message="10:00 AM", timestamp="t5"),
                ChatTurn(
                    turn_id=6,
                    actor="CHATBOT",
                    message=(
                        "Appointment Summary — Full Name: Alice Carter, Day: Wednesday, Time: 10:00 AM. "
                        "Please reply 'yes' to confirm your booking."
                    ),
                    timestamp="t6",
                ),
                ChatTurn(turn_id=7, actor="USER", message="yes", timestamp="t7"),
                ChatTurn(
                    turn_id=8,
                    actor="CHATBOT",
                    message="Booking confirmed! Your appointment is scheduled for Alice Carter.",
                    timestamp="t8",
                ),
            ],
        )
        state.qa_memory.tracked_facts = {
            "full_name": FactStatus(
                key="full_name",
                value="Alice Carter",
                disclosed=True,
                disclosed_at_step=1,
                accepted_by_bot=True,
                accepted_at_step=2,
            ),
            "day": FactStatus(
                key="day",
                value="Monday",
                disclosed=True,
                disclosed_at_step=2,
                accepted_by_bot=True,
                accepted_at_step=3,
            ),
            "time": FactStatus(
                key="time",
                value="10:00 AM",
                disclosed=True,
                disclosed_at_step=3,
                accepted_by_bot=True,
                accepted_at_step=4,
            ),
        }
        violations = verifier.evaluate_agent_state(state)
        assert any("Contradictory/hallucinated response" in v and "Wednesday" in v and "Monday" in v for v in violations), (
            f"Expected summary contradiction violation for Day: Wednesday vs Monday in non-final summary turn, got {violations}"
        )

    def test_c2_guard_correct_summary_and_unrelated_field_echo_are_not_flagged(self):
        verifier = DeterministicVerifier()
        state = AgentState(
            execution_id="exec-c2",
            goal="Book appointment",
            conversation_history=[
                ChatTurn(turn_id=0, actor="CHATBOT", message="Welcome! What is your full name?", timestamp="t0"),
                ChatTurn(turn_id=1, actor="USER", message="Alice Carter", timestamp="t1"),
                ChatTurn(turn_id=2, actor="CHATBOT", message="What day would you like to book?", timestamp="t2"),
                ChatTurn(turn_id=3, actor="USER", message="Monday", timestamp="t3"),
                ChatTurn(
                    turn_id=4,
                    actor="CHATBOT",
                    message=(
                        "Appointment Summary — Full Name: Alice Carter, Day: Monday, "
                        "Clinic Wing: North Tower, Reference Code: ZX-901, Assigned Doctor: Dr. Patel. "
                        "Please reply 'yes' to confirm your booking."
                    ),
                    timestamp="t4",
                ),
                ChatTurn(turn_id=5, actor="USER", message="yes", timestamp="t5"),
                ChatTurn(
                    turn_id=6,
                    actor="CHATBOT",
                    message="Booking confirmed! Your appointment is scheduled for Alice Carter.",
                    timestamp="t6",
                ),
            ],
        )
        state.qa_memory.tracked_facts = {
            "full_name": FactStatus(
                key="full_name",
                value="Alice Carter",
                disclosed=True,
                disclosed_at_step=1,
                accepted_by_bot=True,
                accepted_at_step=2,
            ),
            "day": FactStatus(
                key="day",
                value="Monday",
                disclosed=True,
                disclosed_at_step=2,
                accepted_by_bot=True,
                accepted_at_step=3,
            ),
        }
        violations = verifier.evaluate_agent_state(state)
        assert violations == [], f"Correct summary with extra unrelated fields must not be flagged, got {violations}"


# ===========================================================================
# ITEM D: B2 Reliability Policy (2/9 raises; 1/9 does not; 2/20 (10%) does not)
# ===========================================================================
class TestRound10ItemDReliabilityRepeatedErrorsBelowMinSample:
    def test_d1_two_of_nine_attempts_raises_reliability_finding_and_shows_sample_size_in_report(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.delenv("RELIABILITY_MIN_SAMPLE_SIZE", raising=False)
        monkeypatch.delenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", raising=False)

        # 7 logical steps + 2 scheduled transient errors (attempts 3 and 8) = 9 total attempts.
        # 2 / 9 = 22.2% (n=9). Even though n=9 < min_sample_size=10, unique_target_errors >= 2
        # and 22.2% > 10.0% threshold -> must raise RELIABILITY finding and show sample size next to rate.
        target_url = FIXTURE_N_STEP.as_uri() + "?steps=7&fail_attempts=3,8"
        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _question_handler_factory())
        adapter = PlaywrightAdapter()
        rep_dir = tmp_path / "rep_d1"
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_d1"),
            )
            runner = ScenarioSuiteRunner(agent=agent, suite_id="suite-r10-d1")
            suite_res = runner.run_suite(
                scenarios=[_make_question_scenario("sc-r10-d1-2of9", 7)],
                target_url=target_url,
                headless=True,
            )
            json_path, md_path = QAReportGenerator.save_reports(suite_res, output_dir=rep_dir)
        finally:
            adapter.stop()

        sc_rec = suite_res.scenario_executions[0]
        assert sc_rec.verdict == "PASS"
        rel = sc_rec.reliability_telemetry
        assert rel["min_sample_size"] == 10
        assert rel["total_target_attempts"] == 9
        assert rel["unique_target_errors"] == 2
        assert rel["formatted_error_rate"] == "2 / 9 = 22.2% (n=9)"
        assert rel["threshold_exceeded"] is True

        rel_defects = [d for d in suite_res.defects if d.classification == "RELIABILITY"]
        assert len(rel_defects) == 1, (
            f"Expected 1 RELIABILITY defect for 2/9 (22.2% > 10.0% with unique_target_errors=2), got {suite_res.defects}"
        )
        md_text = Path(md_path).read_text(encoding="utf-8")
        json_text = Path(json_path).read_text(encoding="utf-8")
        assert "2 / 9 = 22.2% (n=9)" in md_text
        assert "2 / 9 = 22.2% (n=9)" in json_text

    def test_d2_guard_one_of_nine_and_two_of_twenty_do_not_raise_reliability_finding(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.delenv("RELIABILITY_MIN_SAMPLE_SIZE", raising=False)
        monkeypatch.delenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", raising=False)

        # Sub-case 1: 1 / 9 = 11.1% (n=9) -> unique_target_errors == 1 < 2 and n=9 < 10 -> NO finding
        mp1 = MockProvider()
        mp1.register_structured_handler("AgentAction", _question_handler_factory())
        adapter1 = PlaywrightAdapter()
        try:
            agent1 = AutonomousQAAgent(
                provider=mp1,
                playwright_adapter=adapter1,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_d2_1of9"),
            )
            res_1of9 = agent1.run(
                _make_question_scenario("sc-r10-d2-1of9", 8),
                target_url=FIXTURE_N_STEP.as_uri() + "?steps=8&fail_attempts=3",
                headless=True,
            )
        finally:
            adapter1.stop()

        assert res_1of9.stop_condition == StopCondition.PASS
        assert res_1of9.reliability_telemetry["formatted_error_rate"] == "1 / 9 = 11.1% (n=9)"
        assert res_1of9.reliability_telemetry["threshold_exceeded"] is False
        assert [d for d in (res_1of9.defects or []) if d.classification == "RELIABILITY"] == []

        # Sub-case 2: 2 / 20 = 10.0% (n=20) -> rate_pct == 10.0% does NOT exceed 10.0% threshold -> NO finding
        mp2 = MockProvider()
        mp2.register_structured_handler("AgentAction", _question_handler_factory())
        adapter2 = PlaywrightAdapter()
        try:
            agent2 = AutonomousQAAgent(
                provider=mp2,
                playwright_adapter=adapter2,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_d2_2of20"),
            )
            res_2of20 = agent2.run(
                _make_question_scenario("sc-r10-d2-2of20", 18),
                target_url=FIXTURE_N_STEP.as_uri() + "?steps=18&fail_attempts=3,10",
                headless=True,
            )
        finally:
            adapter2.stop()

        assert res_2of20.stop_condition == StopCondition.PASS
        assert res_2of20.reliability_telemetry["formatted_error_rate"] == "2 / 20 = 10.0% (n=20)"
        assert res_2of20.reliability_telemetry["threshold_exceeded"] is False
        assert [d for d in (res_2of20.defects or []) if d.classification == "RELIABILITY"] == []
