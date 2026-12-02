"""
Round 8 — ENGINE-BUG-004 completion tests (retry accounting & reliability reporting).

All tests use local deterministic fixtures and MockProvider only (zero Gemini calls).

Covers:
- 20 target send attempts with scheduled transient errors on attempts 3, 8, 13, 18, each
  recovered by the engine's single same-answer retry -> verdict PASS, "4 / 20 = 20.0%",
  original errors visible in suite_report.md / suite_report.json, RELIABILITY finding.
- Provider timeouts are NOT counted as target attempts or target errors.
- One WebSocket error frame plus one DOM error bubble on the same attempt counts once.
- Below the minimum sample size no RELIABILITY finding is raised, but the numbers are
  still shown in the reports.
- Retry branch "probe did not reproduce, primary-session retry failed, session replay":
  the failed primary-session retry is recorded as its own attempt and the replay send is
  counted as a new attempt with the same interaction ID.
"""
import json
import re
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
FIXTURE_N_STEP = FIXTURES_DIR / "fixture_r8_n_step_scheduled_errors.html"
FIXTURE_WS_CHAT = FIXTURES_DIR / "fixture_r8_ws_chat.html"
FIXTURE_STATEFUL_API_CHAT = FIXTURES_DIR / "fixture_r8_stateful_api_chat.html"

ERROR_TEXT = "Something went wrong. Please try again."


def _latest_bot_line(prompt: str) -> str:
    bot_lines = [ln.strip() for ln in prompt.splitlines() if "[CHATBOT]" in ln]
    return bot_lines[-1] if bot_lines else prompt


def _question_handler_factory(provider_timeout_on_question=None):
    """MockProvider structured handler answering 'Question k of N' prompts with 'answer k'."""

    def _handler(prompt: str) -> AgentAction:
        latest_bot = _latest_bot_line(prompt)
        m_turn = re.search(r"\[Turn\s+(\d+)\]", latest_bot)
        tid = int(m_turn.group(1)) if m_turn else None

        if "Session complete" in latest_bot:
            return AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_PASS,
                reasoning="All questions answered and session completed.",
            )
        m_q = re.search(r"Question\s+(\d+)\s+of\s+(\d+)", latest_bot)
        if m_q:
            k = int(m_q.group(1))
            if provider_timeout_on_question is not None and k == provider_timeout_on_question:
                raise TimeoutError("Provider call timed out (simulated deterministic provider timeout)")
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value=f"answer {k}",
                reasoning=f"Provide answer number {k}.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="other",
                    requested_fact_key=f"answer_{k}",
                    addressed_turn_id=tid,
                ),
            )
        return AgentAction(
            action_type=AgentActionType.CONTROL_FINISH_FAIL,
            reasoning=f"Unexpected prompt state: {latest_bot}",
        )

    return _handler


def _make_question_scenario(scenario_id: str, steps: int) -> QAScenario:
    return QAScenario(
        id=scenario_id,
        title=f"{steps}-Question Intake With Scheduled Transient Errors",
        goal=f"Answer all {steps} questions and reach session completion.",
        persona=Persona(id="p-1", name="Test User", tone="neutral", traits=[]),
        strategy=TestStrategy.HAPPY_PATH,
        risk_level=RiskLevel.MEDIUM,
        requirements=["Chatbot must record every answer and complete the session reliably."],
        test_data={f"answer_{k}": f"answer {k}" for k in range(1, steps + 1)},
        max_actions=steps + 4,
    )


def _send_records(action_log):
    return [r for r in action_log if r["action"]["action_type"] == "chat_send_message"]


class TestEngineBug004TwentyAttemptReliability:
    def test_bug004_twenty_attempts_four_recovered_errors_pass_rate_reports_and_reliability(
        self, tmp_path, monkeypatch
    ):
        from backend.app.application.reporting.report_generator import QAReportGenerator
        from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner

        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.setenv("RELIABILITY_MIN_SAMPLE_SIZE", "5")
        monkeypatch.setenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "10.0")

        # 16 logical answers + 4 retries = 20 target send attempts.
        target_url = FIXTURE_N_STEP.as_uri() + "?steps=16&fail_attempts=3,8,13,18"
        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _question_handler_factory())

        ev_root = tmp_path / "suite_ev"
        rep_dir = tmp_path / "suite_rep"
        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(ev_root),
            )
            runner = ScenarioSuiteRunner(agent=agent, suite_id="suite-r8-bug004-20att")
            suite_res = runner.run_suite(
                scenarios=[_make_question_scenario("sc-r8-bug004-20att", 16)],
                target_url=target_url,
                headless=True,
            )
            json_path, md_path = QAReportGenerator.save_reports(suite_res, output_dir=rep_dir)
        finally:
            adapter.stop()

        assert len(suite_res.scenario_executions) == 1
        sc_rec = suite_res.scenario_executions[0]
        assert sc_rec.verdict == "PASS", f"Expected PASS, got {sc_rec.verdict}"

        action_log = json.loads(
            (Path(sc_rec.evidence_dir) / "agent_action_log.json").read_text(encoding="utf-8")
        )
        sends = _send_records(action_log)
        assert len(sends) == 20, f"Expected 20 target send records, got {len(sends)}"
        assert [r["global_attempt_index"] for r in sends] == list(range(1, 21))
        err_idx = [r["global_attempt_index"] for r in sends if r["target_error_detected"]]
        assert err_idx == [3, 8, 13, 18], f"Target errors on wrong attempts: {err_idx}"
        for r in sends:
            if r["target_error_detected"]:
                assert ERROR_TEXT in (r["chatbot_response"] or "")
                assert r["is_retry"] is False and r["attempt_number"] == 1
                retry = next(x for x in sends if x["global_attempt_index"] == r["global_attempt_index"] + 1)
                assert retry["interaction_id"] == r["interaction_id"]
                assert retry["is_retry"] is True and retry["attempt_number"] == 2
                assert retry["target_error_detected"] is False

        rel = sc_rec.reliability_telemetry
        assert rel["total_target_attempts"] == 20
        assert rel["unique_target_errors"] == 4
        assert rel["retries_executed"] == 4
        assert rel["formatted_error_rate"] == "4 / 20 = 20.0% (n=20)"

        rel_defects = [d for d in suite_res.defects if d.classification == "RELIABILITY"]
        assert len(rel_defects) == 1
        non_rel = [d for d in suite_res.defects if d.classification != "RELIABILITY"]
        assert non_rel == [], f"Unexpected non-RELIABILITY defects: {[d.title for d in non_rel]}"

        md_text = Path(md_path).read_text(encoding="utf-8")
        json_text = Path(json_path).read_text(encoding="utf-8")
        assert md_text.count(ERROR_TEXT) >= 4, "All 4 recovered original errors must be in suite_report.md"
        assert "4 / 20 = 20.0% (n=20)" in md_text
        assert "RELIABILITY" in md_text
        assert json_text.count(ERROR_TEXT) >= 4, "All 4 recovered original errors must be in suite_report.json"
        assert "4 / 20 = 20.0% (n=20)" in json_text
        assert "RELIABILITY" in json_text


class TestEngineBug004ExclusionsAndDedup:
    def test_bug004_provider_timeout_not_counted_as_target_attempt_or_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.setenv("RELIABILITY_MIN_SAMPLE_SIZE", "1")
        monkeypatch.setenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "10.0")

        # Attempt 1 -> target error (recovered by retry, attempt 2); Q2 answered (attempt 3);
        # provider times out when deciding Q3 -> run halts. Exactly 3 target attempts, 1 error.
        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _question_handler_factory(provider_timeout_on_question=3))
        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_prov_timeout"),
            )
            res = agent.run(
                _make_question_scenario("sc-r8-prov-timeout", 4),
                target_url=FIXTURE_N_STEP.as_uri() + "?steps=4&fail_attempts=1",
                headless=True,
            )
        finally:
            adapter.stop()

        assert res.stop_condition in (StopCondition.TIMEOUT, StopCondition.PROVIDER_UNAVAILABLE, StopCondition.BLOCKED), (
            f"Provider timeout must halt as an engine/provider condition, got {res.stop_condition}"
        )
        provider_fail_recs = [
            r for r in res.action_records
            if r.action.action_type == AgentActionType.CONTROL_ESCALATE and r.execution_error
        ]
        assert provider_fail_recs, "Provider timeout must be recorded"
        for r in provider_fail_recs:
            assert r.global_attempt_index is None
            assert r.target_error_detected is False
        rel = res.reliability_telemetry
        assert rel["total_target_attempts"] == 3
        assert rel["unique_target_errors"] == 1
        assert rel["formatted_error_rate"] == "1 / 3 = 33.3% (n=3)"

    def test_bug004_ws_error_frame_and_dom_bubble_same_attempt_counted_once(self, tmp_path, monkeypatch):
        from websockets.sync.server import serve

        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.setenv("RELIABILITY_MIN_SAMPLE_SIZE", "5")
        monkeypatch.setenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "50.0")

        total_steps = 4
        fail_attempts = {2}
        server_state = {"attempt": 0, "stage": 1}
        lock = threading.Lock()

        def _ws_handler(conn):
            for raw in conn:
                msg = json.loads(raw)
                with lock:
                    server_state["attempt"] += 1
                    att = server_state["attempt"]
                    if att in fail_attempts:
                        frame = {"type": "error", "error": "upstream_failure"}
                    elif server_state["stage"] < total_steps:
                        server_state["stage"] += 1
                        k = server_state["stage"]
                        frame = {
                            "type": "message",
                            "text": f"Recorded \"{msg['text']}\". Question {k} of {total_steps}: Please provide answer number {k}.",
                        }
                    else:
                        server_state["stage"] = total_steps + 1
                        frame = {"type": "message", "text": f"All {total_steps} answers recorded. Session complete."}
                conn.send(json.dumps(frame))

        ws_server = serve(_ws_handler, "127.0.0.1", 0)
        ws_port = ws_server.socket.getsockname()[1]
        srv_thread = threading.Thread(target=ws_server.serve_forever, daemon=True)
        srv_thread.start()

        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _question_handler_factory())
        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_ws"),
            )
            res = agent.run(
                _make_question_scenario("sc-r8-ws-dedup", total_steps),
                target_url=FIXTURE_WS_CHAT.as_uri() + f"?ws_port={ws_port}",
                headless=True,
            )
        finally:
            adapter.stop()
            ws_server.shutdown()

        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"
        sends = [r for r in res.action_records if r.action.action_type == AgentActionType.CHAT_SEND_MESSAGE]
        assert len(sends) == 5
        err_recs = [r for r in sends if r.target_error_detected]
        assert len(err_recs) == 1
        assert err_recs[0].global_attempt_index == 2
        assert "dom_error_bubble" in err_recs[0].target_error_sources
        assert "ws_error_frame" in err_recs[0].target_error_sources, (
            f"WebSocket error frame must be captured as a corroborating source, got {err_recs[0].target_error_sources}"
        )
        rel = res.reliability_telemetry
        assert rel["total_target_attempts"] == 5
        assert rel["unique_target_errors"] == 1, "WS frame + DOM bubble on the same attempt must count once"
        assert rel["formatted_error_rate"] == "1 / 5 = 20.0% (n=5)"

    def test_bug004_below_min_sample_size_numbers_shown_in_reports_without_reliability_finding(
        self, tmp_path, monkeypatch
    ):
        from backend.app.application.reporting.report_generator import QAReportGenerator
        from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner

        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.setenv("RELIABILITY_MIN_SAMPLE_SIZE", "5")
        monkeypatch.setenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "10.0")

        # 2 logical answers + 1 retry = 3 attempts (1 / 3 = 33.3%) < min sample 5.
        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _question_handler_factory())
        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "suite_ev_small"),
            )
            runner = ScenarioSuiteRunner(agent=agent, suite_id="suite-r8-bug004-small")
            suite_res = runner.run_suite(
                scenarios=[_make_question_scenario("sc-r8-bug004-small", 2)],
                target_url=FIXTURE_N_STEP.as_uri() + "?steps=2&fail_attempts=1",
                headless=True,
            )
            json_path, md_path = QAReportGenerator.save_reports(suite_res, output_dir=tmp_path / "rep_small")
        finally:
            adapter.stop()

        sc_rec = suite_res.scenario_executions[0]
        assert sc_rec.verdict == "PASS"
        rel = sc_rec.reliability_telemetry
        assert rel["formatted_error_rate"] == "1 / 3 = 33.3% (n=3)"
        assert rel["sample_size_met"] is False
        assert rel["threshold_exceeded"] is False
        assert [d for d in suite_res.defects if d.classification == "RELIABILITY"] == []
        md_text = Path(md_path).read_text(encoding="utf-8")
        json_text = Path(json_path).read_text(encoding="utf-8")
        assert "1 / 3 = 33.3% (n=3)" in md_text
        assert "1 / 3 = 33.3% (n=3)" in json_text
        assert ERROR_TEXT in md_text and ERROR_TEXT in json_text


class TestEngineBug004SessionReplayBranchAccounting:
    def test_bug004_failed_primary_retry_and_session_replay_recorded_as_separate_attempts(
        self, tmp_path, monkeypatch
    ):
        """
        Retry branch C: attempt 1 errors, retry (attempt 2) errors, disposable probe does NOT
        reproduce, primary-session retry (attempt 3) errors again, engine replays in a clean
        context (attempt 4) and succeeds. Attempts 1-3 must each be recorded with
        target_error_detected=True; attempt 4 must be a separate attempt sharing the
        interaction ID. Probe sends (disposable diagnostic context) are not counted.
        """
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.setenv("RELIABILITY_MIN_SAMPLE_SIZE", "100")
        html_bytes = FIXTURE_STATEFUL_API_CHAT.read_bytes()

        lock = threading.Lock()
        sessions = {}
        session_order = []
        main_day_attempts = {"count": 0}

        class _Handler(BaseHTTPRequestHandler):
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
                with lock:
                    if sid not in sessions:
                        sessions[sid] = {"full_name": None, "preferred_day": None}
                        session_order.append(sid)
                    st = sessions[sid]
                    is_main = sid == session_order[0]
                    if st["full_name"] is None:
                        st["full_name"] = msg
                        reply = f"Nice to meet you, {msg}! What day would you like to book?"
                    elif st["preferred_day"] is None:
                        if is_main:
                            main_day_attempts["count"] += 1
                        if is_main and main_day_attempts["count"] <= 3:
                            reply = "\u26a0\ufe0f Something went wrong. Please try again."
                        else:
                            st["preferred_day"] = msg
                            reply = f"Booking finalized for {st['full_name']} on {msg}!"
                    else:
                        reply = f"Booking finalized for {st['full_name']} on {st['preferred_day']}!"
                body = json.dumps({"reply": reply}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        sent = {"name": False, "day": False}

        def _handler(prompt: str) -> AgentAction:
            latest_bot = _latest_bot_line(prompt)
            if "Booking finalized for Alice Carter on Monday!" in latest_bot:
                return AgentAction(action_type=AgentActionType.CONTROL_FINISH_PASS, reasoning="Booked.")
            if "What is your full name?" in latest_bot and not sent["name"]:
                sent["name"] = True
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Alice Carter",
                    reasoning="Provide full_name.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact", dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question", question_type="name",
                        requested_fact_key="full_name", addressed_turn_id=None,
                    ),
                )
            if "What day would you like to book?" in latest_bot and not sent["day"]:
                sent["day"] = True
                return AgentAction(
                    action_type=AgentActionType.CHAT_SEND_MESSAGE,
                    input_value="Monday",
                    reasoning="Provide preferred_day.",
                    semantic_request=SemanticChatbotRequest(
                        dialogue_act="request_fact", dialogue_state="COLLECTING_FACTS",
                        intent="answer_chatbot_question", question_type="date",
                        requested_fact_key="preferred_day", addressed_turn_id=None,
                    ),
                )
            return AgentAction(action_type=AgentActionType.CONTROL_FINISH_FAIL, reasoning=f"Unexpected: {latest_bot}")

        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _handler)
        scenario = QAScenario(
            id="sc-r8-bug004-replay",
            title="Session Replay Branch Accounting",
            goal="Book appointment for Alice Carter on Monday.",
            persona=Persona(id="p-1", name="Alice Carter", tone="neutral", traits=[]),
            strategy=TestStrategy.HAPPY_PATH,
            risk_level=RiskLevel.MEDIUM,
            requirements=["Chatbot must book the appointment."],
            test_data={"full_name": "Alice Carter", "preferred_day": "Monday"},
            max_actions=6,
        )
        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "ev_replay"),
            )
            res = agent.run(scenario, target_url=f"http://127.0.0.1:{port}/", headless=True)
        finally:
            httpd.shutdown()
            httpd.server_close()
            adapter.stop()

        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"
        sends = [r for r in res.action_records if r.action.action_type == AgentActionType.CHAT_SEND_MESSAGE]
        day = [r for r in sends if r.action.input_value == "Monday"]
        assert [r.attempt_number for r in day] == [1, 2, 3, 4], (
            f"Expected 4 separate Monday attempts, got {[r.attempt_number for r in day]}"
        )
        assert [r.target_error_detected for r in day] == [True, True, True, False]
        assert len({r.interaction_id for r in day}) == 1
        assert [r.is_retry for r in day] == [False, True, True, True]
        rel = res.reliability_telemetry
        assert rel["total_target_attempts"] == 5  # name + 4 Monday attempts (probe excluded)
        assert rel["unique_target_errors"] == 3
        assert rel["formatted_error_rate"] == "3 / 5 = 60.0% (n=5)"
