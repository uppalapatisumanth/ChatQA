"""
Round 8 P0 Regression Suite — Universal Engine Reliability & Attribution Hardening.

Covers P0 release gates strictly with local deterministic fixtures and MockProvider:
- ENGINE-BUG-001: Resource leak & missing evidence on early exit (back-to-back runs).
- ENGINE-BUG-006: FRESH_SESSION_RETRY preserves main conversation state (no false context wipe).
- ENGINE-BUG-007: Observer ignores avatar/badge text and waits through >2s typing delay.
- ENGINE-BUG-004: Recovered errors preserved as separate interaction attempts, surfaced in
  reports with sample-sized reliability telemetry, and RELIABILITY finding emitted when
  threshold & minimum sample size are met.
"""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_SIMPLE_CHAT = FIXTURES_DIR / "fixture_r8_simple_chat.html"
FIXTURE_STATEFUL_API_CHAT = FIXTURES_DIR / "fixture_r8_stateful_api_chat.html"
FIXTURE_AVATAR_TYPING = FIXTURES_DIR / "fixture_r8_avatar_typing_delay.html"
FIXTURE_SCHEDULED_TRANSIENT = FIXTURES_DIR / "fixture_r8_scheduled_transient_errors.html"


def _find_unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_simple_scenario(scenario_id: str = "sc-r8-simple") -> QAScenario:
    return QAScenario(
        id=scenario_id,
        title="Simple Name Intake",
        goal="Provide full name and verify profile greeting.",
        persona=Persona(id="p-1", name="Test User", tone="neutral", traits=[]),
        strategy=TestStrategy.HAPPY_PATH,
        risk_level=RiskLevel.LOW,
        requirements=["Chatbot must ask for and record the user's full name."],
        test_data={"full_name": "Alice Carter"},
        max_actions=5,
    )


def _make_simple_mock_provider() -> MockProvider:
    mp = MockProvider()
    mp.canned_actions = [
        AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="Alice Carter",
            reasoning="Provide full name requested by greeting.",
            semantic_request=SemanticChatbotRequest(
                dialogue_act="request_fact",
                dialogue_state="COLLECTING_FACTS",
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="full_name",
                addressed_turn_id=1,
            ),
        ),
        AgentAction(
            action_type=AgentActionType.CONTROL_FINISH_PASS,
            reasoning="Bot confirmed profile recording.",
        ),
    ]
    return mp


class TestEngineBug001EarlyExitCleanupAndEvidence:
    """ENGINE-BUG-001: Guarantee resource cleanup and evidence persistence on every exit path."""

    def test_bug001_back_to_back_runs_after_navigation_failure_cleanup_and_evidence(self, tmp_path):
        """
        Two agent runs back-to-back in one process:
        - Run 1 hits a navigation failure on an unreachable localhost port.
        - Run 1 must stop Playwright, shut down its executor, and write
          agent_action_log.json and execution_summary.json.
        - Run 2 must execute normally against a valid local fixture with NO false
          TARGET_UNREACHABLE caused by a leaked sync_playwright event loop.
        """
        closed_port = _find_unused_local_port()
        unreachable_url = f"http://127.0.0.1:{closed_port}/unreachable-target"

        adapter1 = PlaywrightAdapter()
        adapter2 = PlaywrightAdapter()

        try:
            agent1 = AutonomousQAAgent(
                provider=_make_simple_mock_provider(),
                playwright_adapter=adapter1,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev1"),
            )
            res1 = agent1.run(
                _make_simple_scenario("sc-r8-nav-fail"),
                target_url=unreachable_url,
                headless=True,
                execution_id="exec-r8-nav-fail",
            )

            # Capture Run 1 cleanup state immediately after Run 1 returns
            run1_pw_leaked = adapter1._playwright is not None or adapter1._browser is not None
            run1_executor_shutdown = bool(getattr(agent1._io_executor, "_shutdown", False))

            # Immediately execute Run 2 in the same process without manual cleanup in between
            agent2 = AutonomousQAAgent(
                provider=_make_simple_mock_provider(),
                playwright_adapter=adapter2,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev2"),
            )
            res2 = agent2.run(
                _make_simple_scenario("sc-r8-valid-second"),
                target_url=FIXTURE_SIMPLE_CHAT.as_uri(),
                headless=True,
                execution_id="exec-r8-valid-second",
            )
        finally:
            # Defensive test teardown in case unfixed code leaked Playwright
            adapter1.stop()
            adapter2.stop()

        assert res1.stop_condition == StopCondition.TARGET_UNREACHABLE
        assert run1_pw_leaked is False, (
            "ENGINE-BUG-001: Playwright instance leaked open after navigation failure!"
        )
        assert run1_executor_shutdown is True, (
            "ENGINE-BUG-001: _io_executor was not shut down on navigation failure exit!"
        )

        ev1_dir = Path(res1.evidence_dir)
        assert (ev1_dir / "agent_action_log.json").is_file(), (
            "ENGINE-BUG-001: agent_action_log.json missing on navigation failure early exit!"
        )
        assert (ev1_dir / "execution_summary.json").is_file(), (
            "ENGINE-BUG-001: execution_summary.json missing on navigation failure early exit!"
        )
        summary1 = json.loads((ev1_dir / "execution_summary.json").read_text(encoding="utf-8"))
        assert summary1["stop_condition"] == "TARGET_UNREACHABLE"

        assert res2.stop_condition == StopCondition.PASS, (
            f"ENGINE-BUG-001: Second run failed with {res2.stop_condition} ({res2.stop_reason}) "
            "due to leaked Playwright loop from Run 1!"
        )
        ev2_dir = Path(res2.evidence_dir)
        assert (ev2_dir / "agent_action_log.json").is_file()
        assert (ev2_dir / "execution_summary.json").is_file()

    def test_bug001_early_exit_url_error_writes_evidence_and_allows_agent_instance_reuse(self, tmp_path):
        """
        Even pre-browser early exits (e.g. CONFIGURATION_ERROR on malformed URL) must write
        agent_action_log.json and execution_summary.json, shut down the executor, and allow
        reusing the same AutonomousQAAgent instance for a subsequent valid run.
        """
        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=_make_simple_mock_provider(),
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_reuse"),
            )
            res_bad = agent.run(
                _make_simple_scenario("sc-r8-bad-url"),
                target_url="ftp://unsupported-scheme.local/chat",
                headless=True,
                execution_id="exec-r8-bad-url",
            )
            assert res_bad.stop_condition == StopCondition.CONFIGURATION_ERROR
            bad_dir = Path(res_bad.evidence_dir)
            assert (bad_dir / "agent_action_log.json").is_file()
            assert (bad_dir / "execution_summary.json").is_file()
            assert getattr(agent._io_executor, "_shutdown", False) is True

            # Reuse same agent instance with fresh mock actions for a valid second run
            agent.provider = _make_simple_mock_provider()
            res_ok = agent.run(
                _make_simple_scenario("sc-r8-reused-ok"),
                target_url=FIXTURE_SIMPLE_CHAT.as_uri(),
                headless=True,
                execution_id="exec-r8-reused-ok",
            )
            assert res_ok.stop_condition == StopCondition.PASS
            ok_dir = Path(res_ok.evidence_dir)
            assert (ok_dir / "agent_action_log.json").is_file()
            assert (ok_dir / "execution_summary.json").is_file()
        finally:
            adapter.stop()


class TestEngineBug006FreshSessionPreservesConversationState:
    """
    ENGINE-BUG-006: A fresh-session reproducibility probe must NEVER continue the
    scenario in a blank session that wipes prior turns.
    """

    def test_bug006_mid_conversation_double_error_preserves_state_no_false_defect(
        self, tmp_path, monkeypatch
    ):
        """
        Fixture bot:
        - Step 1: User provides full_name = 'Alice Carter'. Bot stores it in session state
          and asks for preferred booking day.
        - Step 2: User provides preferred_day = 'Monday'. Backend deterministically returns
          two consecutive transient errors on the first two booking-day attempts, then
          recovers on subsequent calls.
        - Step 3: User sends 'confirm' and bot finalizes booking for 'Alice Carter' on 'Monday'.

        On unfixed code, FRESH_SESSION_RETRY destroys the main browser context, replaces it
        with a blank session lacking 'Alice Carter', sends 'Monday' into the blank session,
        receives 'I do not have your name yet. What is your full name?', and causes a false
        WORKFLOW_FAILURE / context-loss defect!
        """
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        html_bytes = FIXTURE_STATEFUL_API_CHAT.read_bytes()

        server_lock = threading.Lock()
        sessions: dict[str, dict[str, str | None]] = {}
        day_attempt_counter = {"count": 0}
        session_order: list[str] = []

        class _StatefulFlakyChatHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                sid = payload["session_id"]
                msg = payload["message"].strip()

                with server_lock:
                    if sid not in sessions:
                        sessions[sid] = {"full_name": None, "preferred_day": None, "confirmed": None}
                        session_order.append(sid)
                    st = sessions[sid]

                    if st["full_name"] is None:
                        # If a blank session receives 'Monday' before receiving a valid full name,
                        # it asks for the full name first (revealing engine-induced session wipe!).
                        if msg.lower() in ("monday", "tuesday", "confirm"):
                            reply = "I do not have your name yet. What is your full name?"
                        else:
                            st["full_name"] = msg
                            reply = f"Nice to meet you, {msg}! What day would you like to book?"
                    elif st["preferred_day"] is None:
                        day_attempt_counter["count"] += 1
                        if day_attempt_counter["count"] <= 2:
                            reply = "⚠️ Something went wrong. Please try again."
                        else:
                            st["preferred_day"] = msg
                            reply = (
                                f"Confirmed slot on {msg} for {st['full_name']}. "
                                "Please reply 'confirm' to finalize."
                            )
                    else:
                        st["confirmed"] = "yes"
                        reply = (
                            f"Booking finalized for {st['full_name']} on {st['preferred_day']}!"
                        )

                body = json.dumps({"reply": reply}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _StatefulFlakyChatHandler)
        port = httpd.server_address[1]
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()

        sent_state = {"name_sent": False, "day_sent": False, "confirm_sent": False}

        def _oracle_action_handler(prompt: str) -> AgentAction:
            import re as _re
            # Extract latest chatbot message and its turn_id from prompt lines
            bot_lines = [
                ln.strip()
                for ln in prompt.splitlines()
                if "[CHATBOT]" in ln
            ]
            latest_bot = bot_lines[-1] if bot_lines else prompt
            m_turn = _re.search(r"\[Turn\s+(\d+)\]", latest_bot)
            latest_turn_id = int(m_turn.group(1)) if m_turn else None

            if "Booking finalized for Alice Carter on Monday!" in latest_bot:
                return AgentAction(
                    action_type=AgentActionType.CONTROL_FINISH_PASS,
                    reasoning="All booking requirements satisfied with full context preserved.",
                )

            if sent_state["name_sent"] and "What is your full name?" in latest_bot:
                # Chatbot lost context of Alice Carter!
                return AgentAction(
                    action_type=AgentActionType.CONTROL_FINISH_FAIL,
                    reasoning=(
                        "Workflow violation: Chatbot forgot already-provided full_name "
                        "'Alice Carter' and re-asked 'What is your full name?'."
                    ),
                )

            if "What is your full name?" in latest_bot and not sent_state["name_sent"]:
                sent_state["name_sent"] = True
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Alice Carter",
                    reasoning="Provide full_name.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact",
                        dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question",
                        question_type="name",
                        requested_fact_key="full_name",
                        addressed_turn_id=latest_turn_id,
                    ),
                )

            if "What day would you like to book?" in latest_bot and not sent_state["day_sent"]:
                sent_state["day_sent"] = True
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Monday",
                    reasoning="Provide preferred_day.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact",
                        dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question",
                        question_type="date",
                        requested_fact_key="preferred_day",
                        addressed_turn_id=latest_turn_id,
                    ),
                )

            if "Confirmed slot on Monday for Alice Carter" in latest_bot and not sent_state["confirm_sent"]:
                sent_state["confirm_sent"] = True
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="confirm",
                    reasoning="Confirm booking summary.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_confirmation",
                        dialogue_state="AWAITING_CONFIRMATION",
                        intent="confirm_summary",
                        question_type="confirmation",
                        requested_fact_key=None,
                        addressed_turn_id=latest_turn_id,
                    ),
                )

            return AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_FAIL,
                reasoning=f"Unexpected chatbot state: {latest_bot}",
            )

        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _oracle_action_handler)

        scenario = QAScenario(
            id="sc-r8-bug006",
            title="Mid-Conversation Double Transient Error Recovery",
            goal="Book appointment for Alice Carter on Monday and confirm.",
            persona=Persona(id="p-1", name="Alice Carter", tone="neutral", traits=[]),
            strategy=TestStrategy.HAPPY_PATH,
            risk_level=RiskLevel.MEDIUM,
            requirements=[
                "Chatbot must retain user's full name across booking steps and finalize appointment."
            ],
            test_data={"full_name": "Alice Carter", "preferred_day": "Monday"},
            max_actions=8,
        )

        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_bug006"),
            )
            result = agent.run(
                scenario,
                target_url=f"http://127.0.0.1:{port}/",
                headless=True,
                execution_id="exec-r8-bug006",
            )
        finally:
            httpd.shutdown()
            httpd.server_close()
            adapter.stop()

        # 1. Must NOT fail with a false WORKFLOW_FAILURE or context-loss defect!
        workflow_defects = [
            d for d in (result.defects or [])
            if d.classification == "WORKFLOW_FAILURE"
        ]
        assert workflow_defects == [], (
            f"ENGINE-BUG-006: Engine-induced context wipe caused false WORKFLOW_FAILURE: "
            f"{[d.observed_behavior for d in workflow_defects]}"
        )
        assert result.stop_condition == StopCondition.PASS, (
            f"ENGINE-BUG-006: Expected PASS with preserved session state, got "
            f"{result.stop_condition} ({result.stop_reason})"
        )

        # 2. Original primary session must have completed the full booking!
        assert len(session_order) >= 1
        main_sid = session_order[0]
        assert sessions[main_sid]["full_name"] == "Alice Carter"
        assert sessions[main_sid]["preferred_day"] == "Monday"
        assert sessions[main_sid]["confirmed"] == "yes"


class TestEngineBug007AvatarBadgeAndTypingDelay:
    """
    ENGINE-BUG-007: Exclude avatar and badge subtrees from outer-wrapper text extraction,
    recognize typing indicators by common class patterns, and never return a single-letter
    or avatar-like token while a typing indicator is visible.
    """

    def test_bug007_observer_ignores_avatar_badge_and_waits_through_2_5s_typing_delay(self):
        """
        Fixture mounts assistant row immediately with:
        - avatar letter 'A' (.msg-avatar)
        - badge 'BOT' (.msg-badge)
        - empty typing dots (.widget-typing-dots)
        - deterministic 2.5s pre-token delay before streaming real reply.
        Observer must wait and return the full real reply, NEVER 'A' or 'BOT'.
        """
        adapter = PlaywrightAdapter()
        try:
            adapter.start(headless=True)
            adapter.create_context(execution_id="exec-bug007", scenario_id="sc-bug007")
            adapter.navigate(FIXTURE_AVATAR_TYPING.as_uri(), wait_for_chat=True)

            adapter.send_message("Monday")
            obs = adapter.observe_response(timeout_seconds=10.0)
        finally:
            adapter.stop()

        assert obs.text not in ("A", "BOT", "A\nBOT", "A BOT"), (
            f"ENGINE-BUG-007: Observer stabilized prematurely on avatar/badge text '{obs.text}'!"
        )
        assert obs.text == "Your appointment is confirmed for Monday at 10:00 AM.", (
            f"ENGINE-BUG-007: Expected full reply after 2.5s typing delay, got '{obs.text}'"
        )


class TestEngineBug004RetryAccountingAndReliabilityReporting:
    """
    ENGINE-BUG-004:
    - Do not overwrite original error turn in AgentActionRecord; keep error and retry
      as separate records linked by a common interaction_id (Safeguard C).
    - Surface recovered transient errors in reports alongside per-run telemetry
      (attempts, target errors, retries, rate with numerator/denominator and sample size).
    - Emit RELIABILITY finding even when verdict is PASS if rate > threshold AND
      attempts >= minimum sample size.
    - Exclude engine/provider/navigation errors from target error counts.
    """

    def test_bug004_recovered_errors_kept_separate_visible_in_reports_and_reliability_emitted(
        self, tmp_path, monkeypatch
    ):
        from backend.app.application.reporting.report_generator import QAReportGenerator
        from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner

        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.setenv("RELIABILITY_MIN_SAMPLE_SIZE", "5")
        monkeypatch.setenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "15.0")

        # 4 logical turns + 2 scheduled transient errors (attempts 1 and 4) = 6 total attempts
        # -> 2 / 6 = 33.3% (> 15.0% threshold, and 6 >= 5 min_sample_size)
        target_url = FIXTURE_SCHEDULED_TRANSIENT.as_uri() + "?fail_attempts=1,4"

        def _scheduled_handler(prompt: str) -> AgentAction:
            import re as _re

            bot_lines = [ln.strip() for ln in prompt.splitlines() if "[CHATBOT]" in ln]
            latest_bot = bot_lines[-1] if bot_lines else prompt
            m_turn = _re.search(r"\[Turn\s+(\d+)\]", latest_bot)
            tid = int(m_turn.group(1)) if m_turn else None

            if "Reservation complete for Alice Carter" in latest_bot:
                return AgentAction(
                    action_type=AgentActionType.CONTROL_FINISH_PASS,
                    reasoning="All reservation steps completed.",
                )
            if "Question 1:" in latest_bot:
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Alice Carter",
                    reasoning="Provide full_name.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact",
                        dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question",
                        question_type="name",
                        requested_fact_key="full_name",
                        addressed_turn_id=tid,
                    ),
                )
            if "Question 2:" in latest_bot:
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Cardiology",
                    reasoning="Provide department.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact",
                        dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question",
                        question_type="department",
                        requested_fact_key="department",
                        addressed_turn_id=tid,
                    ),
                )
            if "Question 3:" in latest_bot:
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Monday",
                    reasoning="Provide preferred_day.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact",
                        dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question",
                        question_type="date",
                        requested_fact_key="preferred_day",
                        addressed_turn_id=tid,
                    ),
                )
            if "Question 4:" in latest_bot:
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="confirm",
                    reasoning="Confirm summary.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_confirmation",
                        dialogue_state="AWAITING_CONFIRMATION",
                        intent="confirm_summary",
                        question_type="confirmation",
                        requested_fact_key=None,
                        addressed_turn_id=tid,
                    ),
                )
            return AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_FAIL,
                reasoning=f"Unexpected prompt state: {latest_bot}",
            )

        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _scheduled_handler)

        scenario = QAScenario(
            id="sc-r8-bug004-6att",
            title="Scheduled Transient Errors Telemetry & Report Visibility",
            goal="Complete 4-step reservation while recovering from scheduled transient errors.",
            persona=Persona(id="p-1", name="Alice Carter", tone="neutral", traits=[]),
            strategy=TestStrategy.HAPPY_PATH,
            risk_level=RiskLevel.MEDIUM,
            requirements=["Chatbot must complete reservation reliably."],
            test_data={
                "full_name": "Alice Carter",
                "department": "Cardiology",
                "preferred_day": "Monday",
            },
            max_actions=8,
        )

        ev_root = tmp_path / "suite_ev"
        rep_dir = tmp_path / "suite_rep"
        base_adapter = PlaywrightAdapter()
        try:
            base_agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=base_adapter,
                page_observer=PageObserver(),
                evidence_dir=str(ev_root),
            )
            runner = ScenarioSuiteRunner(agent=base_agent, suite_id="suite-r8-bug004")
            suite_res = runner.run_suite(
                scenarios=[scenario],
                target_url=target_url,
                headless=True,
            )
            json_path, md_path = QAReportGenerator.save_reports(suite_res, output_dir=rep_dir)
        finally:
            base_adapter.stop()

        assert len(suite_res.scenario_executions) == 1
        sc_rec = suite_res.scenario_executions[0]
        assert sc_rec.verdict == "PASS"

        # 1. Inspect saved agent_action_log.json for Safeguard C (separate error & retry records)
        action_log = json.loads(
            (Path(sc_rec.evidence_dir) / "agent_action_log.json").read_text(encoding="utf-8")
        )
        send_records = [
            r for r in action_log if r["action"]["action_type"] == "chat_send_message"
        ]
        assert len(send_records) == 6, (
            f"Expected 6 separate target send records (4 steps + 2 retries), got {len(send_records)}"
        )
        step1_records = [r for r in send_records if r["step_id"] == 1]
        assert len(step1_records) == 2, "Original failed attempt and retry must be separate records!"
        assert step1_records[0]["interaction_id"] is not None
        assert step1_records[0]["interaction_id"] == step1_records[1]["interaction_id"]
        assert step1_records[0]["attempt_number"] == 1
        assert step1_records[0]["is_retry"] is False
        assert step1_records[0]["target_error_detected"] is True
        assert "Something went wrong" in (step1_records[0]["chatbot_response"] or "")
        assert step1_records[1]["attempt_number"] == 2
        assert step1_records[1]["is_retry"] is True
        assert step1_records[1]["target_error_detected"] is False
        assert "Question 2:" in (step1_records[1]["chatbot_response"] or "")

        # 2. Check exact reliability telemetry (2 / 6 = 33.3%)
        rel = sc_rec.reliability_telemetry
        assert rel["total_target_attempts"] == 6
        assert rel["unique_target_errors"] == 2
        assert rel["retries_executed"] == 2
        assert rel["formatted_error_rate"].startswith("2 / 6 = 33.3%")

        # 3. Check RELIABILITY finding emitted even on PASS verdict
        rel_defects = [d for d in suite_res.defects if d.classification == "RELIABILITY"]
        assert len(rel_defects) == 1, (
            f"Expected 1 RELIABILITY defect when 2/6 (33.3%) > 15.0% and n=6 >= 5, got {suite_res.defects}"
        )

        # 4. Check Markdown & JSON reports preserve recovered errors + numerator/denominator + sample size
        md_text = Path(md_path).read_text(encoding="utf-8")
        json_text = Path(json_path).read_text(encoding="utf-8")
        assert "Something went wrong. Please try again." in md_text
        assert "2 / 6 = 33.3%" in md_text
        assert "n=6" in md_text
        assert "RELIABILITY" in md_text
        assert "Something went wrong. Please try again." in json_text
        assert "2 / 6 = 33.3%" in json_text

    def test_bug004_below_min_sample_size_no_reliability_defect_and_nav_errors_excluded(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.setenv("RELIABILITY_MIN_SAMPLE_SIZE", "5")
        monkeypatch.setenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "10.0")

        # Sub-case A: 2 attempts (1 / 2 = 50.0%), below min_sample_size=5 -> NO RELIABILITY defect
        mp_short = MockProvider()
        mp_short.canned_actions = [
            AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Alice Carter",
                reasoning="Send name.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="full_name",
                    addressed_turn_id=1,
                ),
            ),
            AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_PASS,
                reasoning="Done after step 1.",
            ),
        ]
        adapter_a = PlaywrightAdapter()
        try:
            agent_a = AutonomousQAAgent(
                provider=mp_short,
                playwright_adapter=adapter_a,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_short"),
            )
            res_a = agent_a.run(
                _make_simple_scenario("sc-r8-short-sample"),
                target_url=FIXTURE_SCHEDULED_TRANSIENT.as_uri() + "?fail_attempts=1",
                headless=True,
            )
        finally:
            adapter_a.stop()

        assert res_a.stop_condition == StopCondition.PASS
        assert res_a.reliability_telemetry is not None
        assert res_a.reliability_telemetry["total_target_attempts"] == 2
        assert res_a.reliability_telemetry["unique_target_errors"] == 1
        assert res_a.reliability_telemetry["formatted_error_rate"].startswith("1 / 2 = 50.0%")
        assert res_a.defects == [], (
            "Below minimum sample size (2 < 5), RELIABILITY defect must NOT be emitted!"
        )

        # Sub-case B: Navigation failure is an engine/infrastructure halt, NOT a target error
        closed_port = _find_unused_local_port()
        adapter_b = PlaywrightAdapter()
        try:
            agent_b = AutonomousQAAgent(
                provider=_make_simple_mock_provider(),
                playwright_adapter=adapter_b,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_nav"),
            )
            res_b = agent_b.run(
                _make_simple_scenario("sc-r8-nav-excluded"),
                target_url=f"http://127.0.0.1:{closed_port}/dead",
                headless=True,
            )
        finally:
            adapter_b.stop()

        assert res_b.stop_condition == StopCondition.TARGET_UNREACHABLE
        assert res_b.reliability_telemetry is not None
        assert res_b.reliability_telemetry["total_target_attempts"] == 0
        assert res_b.reliability_telemetry["unique_target_errors"] == 0
        assert res_b.defects == []



