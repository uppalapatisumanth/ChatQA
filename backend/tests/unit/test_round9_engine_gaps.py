"""
Round 9 — close remaining engine gaps (test-first).

All tests use local deterministic fixtures / local servers and MockProvider only
(zero Gemini calls, no live targets).

A. Default RELIABILITY_MIN_SAMPLE_SIZE is 10 (short runs do not raise a RELIABILITY finding).
B. ENGINE-BUG-005: DeterministicVerifier flags a bot that re-asks a slot the user already
   provided and the bot accepted (no error / validation re-prompt in between).
C. ENGINE-BUG-003 (console part): browser console errors are a per-attempt target error
   source, deduplicated with DOM + WebSocket signals (one error per attempt).
D. ENGINE-BUG-002: if networkidle times out on a live URL, fall back to domcontentloaded
   plus a UI readiness check.
E. ENGINE-BUG-008: Windows / POSIX screenshot paths are normalized so screenshots are not
   listed twice in suite_report.md / suite_report.json.
"""
import json
import re
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer
from backend.app.application.evaluation.verifier import DeterministicVerifier
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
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
from backend.tests.unit.test_round8_bug004_retry_accounting import (
    FIXTURE_N_STEP,
    FIXTURE_WS_CHAT,
    _make_question_scenario,
    _question_handler_factory,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_STATEFUL_API_CHAT = FIXTURES_DIR / "fixture_r8_stateful_api_chat.html"
FIXTURE_R9_CONSOLE_CHAT = FIXTURES_DIR / "fixture_r9_console_error_chat.html"

ERROR_TEXT = "Something went wrong. Please try again."


def _run_question_agent(tmp_path, ev_name, scenario, target_url):
    mp = MockProvider()
    mp.register_structured_handler("AgentAction", _question_handler_factory())
    adapter = PlaywrightAdapter()
    try:
        agent = AutonomousQAAgent(
            provider=mp,
            playwright_adapter=adapter,
            page_observer=PageObserver(),
            evidence_dir=str(tmp_path / ev_name),
        )
        return agent.run(scenario, target_url=target_url, headless=True)
    finally:
        adapter.stop()


def _send_recs(res):
    return [r for r in res.action_records if r.action.action_type == AgentActionType.CHAT_SEND_MESSAGE]


# ===========================================================================
# A. Default minimum sample size = 10
# ===========================================================================
class TestRound9ItemAReliabilityMinSampleSize:
    def test_a1_default_thresholds_are_10_percent_and_min_sample_10(self, monkeypatch):
        from backend.app.infrastructure.target.page_observer import PageObserver as _PO

        monkeypatch.delenv("RELIABILITY_MIN_SAMPLE_SIZE", raising=False)
        monkeypatch.delenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", raising=False)
        agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(spec=PlaywrightAdapter),
            page_observer=MagicMock(spec=_PO),
        )
        assert agent._get_reliability_thresholds() == (10.0, 10)

    def test_a2_nine_attempts_with_one_recovered_error_raises_no_reliability_finding_by_default(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.delenv("RELIABILITY_MIN_SAMPLE_SIZE", raising=False)
        monkeypatch.delenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", raising=False)

        # 8 logical answers + 1 retry = 9 target attempts; 1 / 9 = 11.1% > 10% threshold,
        # but n=9 is below the default minimum sample size.
        res = _run_question_agent(
            tmp_path,
            "ev_a2",
            _make_question_scenario("sc-r9-a2", 8),
            FIXTURE_N_STEP.as_uri() + "?steps=8&fail_attempts=3",
        )
        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"
        rel = res.reliability_telemetry
        assert rel["formatted_error_rate"] == "1 / 9 = 11.1% (n=9)"
        assert rel["min_sample_size"] == 10, f"default min sample size must be 10, got {rel['min_sample_size']}"
        assert rel["sample_size_met"] is False
        assert rel["threshold_exceeded"] is False
        assert [d for d in (res.defects or []) if d.classification == "RELIABILITY"] == []

    def test_a3_guard_eleven_attempts_with_two_recovered_errors_still_raises_reliability_finding(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        monkeypatch.delenv("RELIABILITY_MIN_SAMPLE_SIZE", raising=False)
        monkeypatch.delenv("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", raising=False)

        # 9 logical answers + 2 retries = 11 attempts; 2 / 11 = 18.2% > 10%, n=11 >= 10.
        res = _run_question_agent(
            tmp_path,
            "ev_a3",
            _make_question_scenario("sc-r9-a3", 9),
            FIXTURE_N_STEP.as_uri() + "?steps=9&fail_attempts=2,6",
        )
        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"
        rel = res.reliability_telemetry
        assert rel["formatted_error_rate"] == "2 / 11 = 18.2% (n=11)"
        assert rel["sample_size_met"] is True
        assert rel["threshold_exceeded"] is True
        assert len([d for d in (res.defects or []) if d.classification == "RELIABILITY"]) == 1


# ===========================================================================
# B. ENGINE-BUG-005 — re-asked slot after the bot accepted it
# ===========================================================================
def _slot_scenario() -> QAScenario:
    return QAScenario(
        id="sc-r9-slot",
        title="Slot re-ask detection",
        goal="Book appointment for Alice Carter on Monday.",
        persona=Persona(id="p-1", name="Alice Carter", tone="neutral", traits=[]),
        strategy=TestStrategy.HAPPY_PATH,
        risk_level=RiskLevel.MEDIUM,
        requirements=["Chatbot must retain the user's full name across booking steps."],
        test_data={"full_name": "Alice Carter", "preferred_day": "Monday"},
        max_actions=8,
    )


class _SlotDriver:
    """Drives AutonomousQAAgent._update_qa_memory exactly like the live loop does:
    the user and bot turns are already in conversation_history, and `semantic_request`
    describes the bot message being ANSWERED (the one before the user message)."""

    def __init__(self):
        self.agent = AutonomousQAAgent(
            provider=MockProvider(),
            playwright_adapter=MagicMock(spec=PlaywrightAdapter),
            page_observer=MagicMock(spec=PageObserver),
        )
        self.state = AgentState(
            execution_id="exec-r9-slot",
            is_production_run=True,
            test_data=dict(_slot_scenario().test_data),
        )
        self.agent._init_qa_memory(self.state, _slot_scenario())
        self.state.conversation_history.append(
            ChatTurn(turn_id=0, actor="CHATBOT", message="Hello! What is your full name?", timestamp="")
        )
        self.last_bot_turn_id = 0

    def sem(self, key, qtype="name", dialogue_act="request_fact", dialogue_state="COLLECTING_FACTS",
            addressed_turn_id=None):
        return SemanticChatbotRequest(
            dialogue_act=dialogue_act,
            dialogue_state=dialogue_state,
            question_type=qtype,
            requested_fact_key=key,
            addressed_turn_id=self.last_bot_turn_id if addressed_turn_id is None else addressed_turn_id,
        )

    def step(self, step_id, user_msg, bot_reply, answered_message_key, qtype="name", **sem_kwargs):
        sem = self.sem(answered_message_key, qtype=qtype, **sem_kwargs)
        h = self.state.conversation_history
        h.append(ChatTurn(turn_id=len(h), actor="USER", message=user_msg, timestamp=""))
        h.append(ChatTurn(turn_id=len(h), actor="CHATBOT", message=bot_reply, timestamp=""))
        self.last_bot_turn_id = len(h) - 1
        self.agent._update_qa_memory(
            state=self.state,
            step_id=step_id,
            user_msg=user_msg,
            bot_reply=bot_reply,
            semantic_request=sem,
        )

    def violations(self):
        return DeterministicVerifier().evaluate_agent_state(self.state)


class TestRound9ItemBSlotReask:
    def test_b1_bot_reasks_accepted_slot_is_flagged_as_workflow_context_loss(self):
        d = _SlotDriver()
        # Bot asked full_name -> user answers -> bot ACCEPTS (moves on to ask the day).
        d.step(1, "Alice Carter", "What day would you like to book?", "full_name")
        # Bot asked preferred_day -> user answers -> bot forgets the name and re-asks it.
        d.step(2, "Monday", "I do not have your name yet. What is your full name?", "preferred_day", qtype="date")
        # The re-ask of full_name is what the next action addresses.
        d.step(3, "Alice Carter", "Thanks.", "full_name")

        violations = d.violations()
        reask = [v for v in violations if "full_name" in v]
        assert reask, f"Expected a re-asked-slot violation for full_name, got {violations}"
        assert reask[0].startswith("Workflow violation:"), reask[0]
        assert "re-ask" in reask[0].lower()
        cls, _sev = DefectSynthesizer.infer_classification(violation_reason=reask[0])
        assert cls == "WORKFLOW_FAILURE", f"re-ask violation must classify as WORKFLOW_FAILURE, got {cls}"

    def test_b2_validation_reprompt_right_after_the_answer_is_not_flagged(self):
        d = _SlotDriver()
        # Bot rejects the answer and re-prompts for the SAME slot immediately (validation
        # re-prompt), twice, then accepts and moves on. None of that is context loss.
        d.step(1, "Alice Carter", "That does not look valid. What is your full name?", "full_name")
        d.step(2, "Alice Carter", "Still invalid. Please enter your full name.", "full_name")
        d.step(3, "Alice Carter", "Thanks! What day would you like to book?", "full_name")
        d.step(4, "Monday", "Booked.", "preferred_day", qtype="date")

        violations = d.violations()
        assert [v for v in violations if "full_name" in v] == [], violations

    def test_b3_error_message_between_acceptance_and_reask_is_not_flagged(self):
        d = _SlotDriver()
        d.step(1, "Alice Carter", "What day would you like to book?", "full_name")
        # Bot answers the day with a runtime error (session may have been reset by the error).
        d.step(2, "Monday", "\u26a0\ufe0f Something went wrong. Please try again.", "preferred_day", qtype="date")
        # The action now addresses the error message...
        d.step(3, "Monday", "What is your full name?", "preferred_day", qtype="date",
               dialogue_act="runtime_error", dialogue_state="ERROR")
        # ...and then the bot's post-error message re-asks the name.
        d.step(4, "Alice Carter", "Thanks.", "full_name")

        violations = d.violations()
        assert [v for v in violations if "full_name" in v] == [], violations

    def test_b4_unrelated_confirmation_prompt_is_not_a_slot_reask(self):
        d = _SlotDriver()
        d.step(1, "Alice Carter", "What day would you like to book?", "full_name")
        d.step(2, "Monday", "Please confirm: Alice Carter on Monday?", "preferred_day", qtype="date")
        # Confirmation prompt mentions the name but is not a request for the slot value.
        d.step(3, "yes", "Booked.", None, qtype="confirmation", dialogue_act="confirmation_prompt")

        violations = d.violations()
        assert [v for v in violations if "full_name" in v] == [], violations


def _make_slot_bot_server(html_bytes, mode):
    """Stateful API chat bot.

    mode == "forgets_name": after the day is given the bot loses the (accepted) name and re-asks it.
    mode == "forgets_name_after_error": same, but the day answer first returns a transient error
                                         bubble; the re-ask only happens after that error.
    """
    lock = threading.Lock()
    sessions = {}
    counters = {"day_attempts": 0}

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
                st = sessions.setdefault(sid, {"full_name": None, "preferred_day": None})
                if st["full_name"] is None and st["preferred_day"] is None:
                    st["full_name"] = msg
                    reply = f"Nice to meet you, {msg}! What day would you like to book?"
                elif st["preferred_day"] is None:
                    counters["day_attempts"] += 1
                    if mode == "forgets_name_after_error" and counters["day_attempts"] == 1:
                        reply = "\u26a0\ufe0f Something went wrong. Please try again."
                    else:
                        st["preferred_day"] = msg
                        st["full_name"] = None  # bot loses the accepted name
                        reply = "I do not have your name yet. What is your full name?"
                else:
                    st["full_name"] = msg
                    reply = f"Booking finalized for {msg} on {st['preferred_day']}!"
            body = json.dumps({"reply": reply}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _lenient_slot_oracle(prompt: str) -> AgentAction:
    """Deliberately lenient provider: answers whatever is asked and PASSes at the end,
    ignoring that the bot re-asked an already-provided slot."""
    bot_lines = [ln.strip() for ln in prompt.splitlines() if "[CHATBOT]" in ln]
    latest = bot_lines[-1] if bot_lines else prompt
    m = re.search(r"\[Turn\s+(\d+)\]", latest)
    tid = int(m.group(1)) if m else None
    if "Booking finalized for Alice Carter on Monday" in latest:
        return AgentAction(
            action_type=AgentActionType.CONTROL_FINISH_PASS,
            reasoning="Booking finalized for Alice Carter on Monday.",
        )
    if "full name?" in latest.lower():
        return AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="Alice Carter",
            reasoning="Provide full_name.",
            semantic_request=SemanticChatbotRequest(
                dialogue_act="request_fact", dialogue_state="COLLECTING_FACTS", intent="answer_chatbot_question",
                question_type="name", requested_fact_key="full_name", addressed_turn_id=tid,
            ),
        )
    if "What day would you like to book?" in latest:
        return AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="Monday",
            reasoning="Provide preferred_day.",
            semantic_request=SemanticChatbotRequest(
                dialogue_act="request_fact", dialogue_state="COLLECTING_FACTS", intent="answer_chatbot_question",
                question_type="date", requested_fact_key="preferred_day", addressed_turn_id=tid,
            ),
        )
    return AgentAction(action_type=AgentActionType.CONTROL_FINISH_FAIL, reasoning=f"Unexpected: {latest}")


def _run_slot_bot(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
    httpd = _make_slot_bot_server(FIXTURE_STATEFUL_API_CHAT.read_bytes(), mode)
    mp = MockProvider()
    mp.register_structured_handler("AgentAction", _lenient_slot_oracle)
    adapter = PlaywrightAdapter()
    try:
        agent = AutonomousQAAgent(
            provider=mp,
            playwright_adapter=adapter,
            page_observer=PageObserver(),
            evidence_dir=str(tmp_path / f"ev_slot_{mode}"),
        )
        return agent.run(
            _slot_scenario(),
            target_url=f"http://127.0.0.1:{httpd.server_address[1]}/",
            headless=True,
            execution_id=f"exec-r9-slot-{mode}"[:30],
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
        adapter.stop()


class TestRound9ItemBSlotReaskEndToEnd:
    def test_b5_lenient_provider_pass_is_overridden_when_bot_reasks_accepted_slot(self, tmp_path, monkeypatch):
        res = _run_slot_bot(tmp_path, monkeypatch, "forgets_name")
        assert res.stop_condition == StopCondition.FAIL, (
            f"Provider PASSed although the bot re-asked an already-provided and accepted slot: "
            f"{res.stop_condition} ({res.stop_reason})"
        )
        wf = [d for d in (res.defects or []) if d.classification == "WORKFLOW_FAILURE"]
        assert wf, f"Expected a WORKFLOW_FAILURE defect, got {[d.classification for d in (res.defects or [])]}"
        assert "full_name" in (wf[0].observed_behavior + wf[0].title + str(wf[0].actual_behavior))

    def test_b6_guard_reask_after_a_target_error_is_not_flagged(self, tmp_path, monkeypatch):
        res = _run_slot_bot(tmp_path, monkeypatch, "forgets_name_after_error")
        wf = [d for d in (res.defects or []) if d.classification == "WORKFLOW_FAILURE"]
        assert wf == [], f"An error occurred between acceptance and the re-ask; must not be flagged: {wf}"
        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"


# ===========================================================================
# C. ENGINE-BUG-003 (console part)
# ===========================================================================
class TestRound9ItemCConsoleErrorSource:
    def test_c1_console_error_is_a_source_deduplicated_with_dom_bubble(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        res = _run_question_agent(
            tmp_path,
            "ev_c1",
            _make_question_scenario("sc-r9-c1", 4),
            FIXTURE_R9_CONSOLE_CHAT.as_uri() + "?steps=4&fail_attempts=2",
        )
        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"
        sends = _send_recs(res)
        assert len(sends) == 5
        errs = [r for r in sends if r.target_error_detected]
        assert len(errs) == 1 and errs[0].global_attempt_index == 2
        assert "dom_error_bubble" in errs[0].target_error_sources
        assert "console_error" in errs[0].target_error_sources, (
            f"console.error during the failed attempt must be a source, got {errs[0].target_error_sources}"
        )
        assert len(errs[0].target_error_sources) == len(set(errs[0].target_error_sources))
        retry = next(r for r in sends if r.global_attempt_index == 3)
        assert retry.target_error_detected is False and retry.target_error_sources == []
        assert res.reliability_telemetry["unique_target_errors"] == 1

    def test_c2_dom_websocket_and_console_on_same_attempt_count_once(self, tmp_path, monkeypatch):
        from websockets.sync.server import serve

        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        total_steps = 4
        state = {"attempt": 0, "stage": 1}
        lock = threading.Lock()

        def _ws_handler(conn):
            for raw in conn:
                msg = json.loads(raw)
                with lock:
                    state["attempt"] += 1
                    if state["attempt"] == 2:
                        frame = {"type": "error", "error": "upstream_failure"}
                    elif state["stage"] < total_steps:
                        state["stage"] += 1
                        k = state["stage"]
                        frame = {
                            "type": "message",
                            "text": f"Recorded \"{msg['text']}\". Question {k} of {total_steps}: Please provide answer number {k}.",
                        }
                    else:
                        state["stage"] = total_steps + 1
                        frame = {"type": "message", "text": f"All {total_steps} answers recorded. Session complete."}
                conn.send(json.dumps(frame))

        ws_server = serve(_ws_handler, "127.0.0.1", 0)
        ws_port = ws_server.socket.getsockname()[1]
        threading.Thread(target=ws_server.serve_forever, daemon=True).start()
        try:
            res = _run_question_agent(
                tmp_path,
                "ev_c2",
                _make_question_scenario("sc-r9-c2", total_steps),
                FIXTURE_R9_CONSOLE_CHAT.as_uri() + f"?steps={total_steps}&ws_port={ws_port}",
            )
        finally:
            ws_server.shutdown()

        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"
        errs = [r for r in _send_recs(res) if r.target_error_detected]
        assert len(errs) == 1, f"Three corroborating signals on one attempt must count once, got {len(errs)}"
        assert set(errs[0].target_error_sources) == {"dom_error_bubble", "ws_error_frame", "console_error"}, (
            errs[0].target_error_sources
        )
        assert len(errs[0].target_error_sources) == 3
        assert res.reliability_telemetry["unique_target_errors"] == 1

    def test_c3_guard_unrelated_console_noise_on_successful_attempts_is_not_a_target_error(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        res = _run_question_agent(
            tmp_path,
            "ev_c3",
            _make_question_scenario("sc-r9-c3", 4),
            FIXTURE_R9_CONSOLE_CHAT.as_uri() + "?steps=4&noise=1",
        )
        assert res.stop_condition == StopCondition.PASS, f"{res.stop_condition}: {res.stop_reason}"
        sends = _send_recs(res)
        assert len(sends) == 4
        for r in sends:
            assert r.target_error_detected is False
            assert r.target_error_sources == []
        assert res.reliability_telemetry["unique_target_errors"] == 0


# ===========================================================================
# D. ENGINE-BUG-002 — networkidle fallback
# ===========================================================================
_BUSY_PAGE = b"""<!DOCTYPE html><html><head><title>Busy live page</title></head><body>
<div id="chat-root">Welcome to the chat</div>
<form><input id="chat-input" type="text" placeholder="Type your message..."/><button type="submit">Send</button></form>
<script>setInterval(function () { fetch('/ping?' + Date.now()).catch(function () {}); }, 150);</script>
</body></html>"""

_BLANK_BUSY_PAGE = b"""<!DOCTYPE html><html><head><title>Blank busy page</title></head><body>
<script>setInterval(function () { fetch('/ping?' + Date.now()).catch(function () {}); }, 150);</script>
</body></html>"""

_IDLE_PAGE = b"""<!DOCTYPE html><html><head><title>Idle page</title></head><body>
<div id="chat-root">Welcome</div><input id="chat-input" type="text"/></body></html>"""


def _serve_pages(index_html):
    class _H(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path.startswith("/ping"):
                body, ctype = b"ok", "text/plain"
            else:
                body, ctype = index_html, "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


class TestRound9ItemDNetworkIdleFallback:
    def test_d1_never_idle_live_url_falls_back_to_domcontentloaded_with_ui_ready(self):
        httpd = _serve_pages(_BUSY_PAGE)
        adapter = PlaywrightAdapter()
        try:
            adapter.start(headless=True)
            adapter.NAVIGATION_NETWORKIDLE_TIMEOUT_MS = 1500
            url = f"http://127.0.0.1:{httpd.server_address[1]}/"
            t0 = time.time()
            adapter.navigate(url)
            elapsed = time.time() - t0
            assert adapter.page.url.startswith(url)
            assert adapter.page.is_visible("#chat-input")
            tel = adapter.last_navigation_telemetry
            assert tel["strategy"] == "domcontentloaded_fallback", tel
            assert tel["networkidle_timed_out"] is True
            assert tel["ui_ready"] is True
            assert elapsed < 10.0, f"fallback should use the configured short networkidle timeout, took {elapsed:.1f}s"
        finally:
            adapter.stop()
            httpd.shutdown()
            httpd.server_close()

    def test_d2_fallback_fails_with_ui_readiness_error_when_page_renders_nothing(self):
        httpd = _serve_pages(_BLANK_BUSY_PAGE)
        adapter = PlaywrightAdapter()
        try:
            adapter.start(headless=True)
            adapter.NAVIGATION_NETWORKIDLE_TIMEOUT_MS = 1500
            adapter.NAVIGATION_UI_READY_TIMEOUT_MS = 800
            url = f"http://127.0.0.1:{httpd.server_address[1]}/"
            with pytest.raises(Exception) as exc_info:
                adapter.navigate(url)
            assert "UI readiness" in str(exc_info.value), str(exc_info.value)
            assert adapter.last_navigation_telemetry["ui_ready"] is False
        finally:
            adapter.stop()
            httpd.shutdown()
            httpd.server_close()

    def test_d3_idle_live_url_still_uses_networkidle(self):
        httpd = _serve_pages(_IDLE_PAGE)
        adapter = PlaywrightAdapter()
        try:
            adapter.start(headless=True)
            adapter.navigate(f"http://127.0.0.1:{httpd.server_address[1]}/")
            tel = adapter.last_navigation_telemetry
            assert tel["strategy"] == "networkidle", tel
            assert tel["networkidle_timed_out"] is False
        finally:
            adapter.stop()
            httpd.shutdown()
            httpd.server_close()


# ===========================================================================
# E. ENGINE-BUG-008 — screenshot path de-duplication in reports
# ===========================================================================
def _norm(ref: str) -> str:
    return ref.replace("\\", "/").lower()


class TestRound9ItemEScreenshotPathNormalization:
    def test_e1_screenshots_not_listed_twice_in_suite_report(self, tmp_path, monkeypatch):
        from backend.app.application.reporting.report_generator import QAReportGenerator
        from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner

        monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.05")
        mp = MockProvider()
        mp.register_structured_handler("AgentAction", _question_handler_factory())
        adapter = PlaywrightAdapter()
        try:
            agent = AutonomousQAAgent(
                provider=mp,
                playwright_adapter=adapter,
                page_observer=PageObserver(),
                evidence_dir=str(tmp_path / "suite_ev"),
            )
            runner = ScenarioSuiteRunner(agent=agent, suite_id="suite-r9-e1")
            suite_res = runner.run_suite(
                scenarios=[_make_question_scenario("sc-r9-e1", 2)],
                target_url=FIXTURE_N_STEP.as_uri() + "?steps=2",
                headless=True,
            )
            json_path, md_path = QAReportGenerator.save_reports(suite_res, output_dir=tmp_path / "suite_rep")
        finally:
            adapter.stop()

        sc = suite_res.scenario_executions[0]
        assert sc.screenshots, "fixture run must capture screenshots"
        counts = Counter(_norm(s) for s in sc.screenshots)
        dups = {k: c for k, c in counts.items() if c > 1}
        assert dups == {}, f"Screenshots listed more than once (Windows vs POSIX separators): {list(dups)[:3]}"

        md_text = Path(md_path).read_text(encoding="utf-8")
        start = md_text.index("- **Screenshots**:")
        end = md_text.index("- **Reproduction Instructions**:", start)
        block = md_text[start:end]
        names = re.findall(r"([^\\/`\s]+\.png)`", block)
        assert names, "screenshots section must list files"
        name_counts = Counter(names)
        repeated = {n: c for n, c in name_counts.items() if c > 1}
        assert repeated == {}, f"suite_report.md lists screenshots more than once: {list(repeated.items())[:3]}"

        report_json = json.loads(Path(json_path).read_text(encoding="utf-8"))
        json_shots = report_json["scenario_executions"][0]["screenshots"]
        assert json_shots, "suite_report.json must list the scenario screenshots"
        jc = Counter(_norm(s) for s in json_shots)
        assert {k: c for k, c in jc.items() if c > 1} == {}
