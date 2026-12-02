"""
Round 12 Real Chromium CDP Integration Tests.

Validates end-to-end integration against an actual disposable Chromium process
running with --remote-debugging-port on a temporary, isolated user-data-dir.

Covers all Phase 2 requirements:
 1. Start a real Chrome instance with remote debugging enabled.
 2. Connect ChatQA through CDP.
 3. Discover and attach to the correct existing browser context and page.
 4. Verify existing cookies and browser session state (including localStorage) remain accessible.
 5. Execute a controlled interaction.
 6. Pause and resume execution in a controlled worker thread.
 7. Stop the ChatQA agent separately.
 8. Verify the original Chrome process remains running after agent stop.
 9. Verify the original browser context and tabs remain open.
10. Disconnect and reconnect safely.
11. Verify startup failure when CDP is unavailable without attempting isolated launch.
12. Verify behavior when the attached tab closes unexpectedly during active execution.

Safety:
- Uses a temporary disposable test profile directory. Never accesses the user's personal profile.
- Skips with a clear reason if Chromium executable is not found.
"""
import http.server
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Generator, Optional, Tuple
from unittest.mock import patch

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import StopCondition
from backend.app.domain.models.conversation import BotObservation
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.session import BrowserMode, SessionConfig
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ---------------------------------------------------------------------------
# Helpers & Local Test Server
# ---------------------------------------------------------------------------

def _get_chromium_executable() -> Optional[str]:
    """Locate Chromium executable path via Playwright or standard local installations."""
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            exe = p.chromium.executable_path
            if exe and os.path.exists(exe):
                return exe
    except Exception:
        pass

    candidates = [
        r"C:\Users\Quanteon\AppData\Local\ms-playwright\chromium-1217\chrome-win64\chrome.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _find_free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _LocalChatbotHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        # Set a test session cookie to verify authenticated session preservation
        self.send_header("Set-Cookie", "qa_auth_token=AUTH-SECRET-XYZ-999; Path=/; HttpOnly")
        self.end_headers()
        html = """<!DOCTYPE html>
<html>
<head><title>Authorized QA Chatbot</title></head>
<body>
  <h1>Local Test Chatbot</h1>
  <div id="chat-messages">
    <div class="bot-msg">Welcome to Support! What is your full name?</div>
  </div>
  <textarea id="chat-input" placeholder="Type your message..."></textarea>
  <button id="send-btn" onclick="sendMessage()">Send</button>

  <script>
    // Initialize test localStorage entry to simulate preexisting client session state
    if (!localStorage.getItem('qa_session_token')) {
      localStorage.setItem('qa_session_token', 'LOCAL-STORAGE-SESSION-789');
    }

    function sendMessage() {
      const input = document.getElementById('chat-input');
      const val = input.value.trim();
      if (!val) return;
      const msgs = document.getElementById('chat-messages');
      const userDiv = document.createElement('div');
      userDiv.className = 'user-msg';
      userDiv.textContent = val;
      msgs.appendChild(userDiv);
      input.value = '';

      setTimeout(() => {
        const botDiv = document.createElement('div');
        botDiv.className = 'bot-msg';
        botDiv.textContent = 'Hello ' + val + '! Your request has been recorded.';
        msgs.appendChild(botDiv);
      }, 50);
    }
  </script>
</body>
</html>"""
        self.wfile.write(html.encode("utf-8"))

    def log_message(self, format, *args):
        pass  # Suppress server request logging during tests


class RealChromeProcess:
    """Manages a disposable Chrome process launched with remote debugging."""

    def __init__(self, cdp_port: int, http_port: int, tmp_profile: str, proc: subprocess.Popen):
        self.cdp_port = cdp_port
        self.http_port = http_port
        self.tmp_profile = tmp_profile
        self.proc = proc
        self.cdp_url = f"http://127.0.0.1:{cdp_port}"
        self.app_url = f"http://127.0.0.1:{http_port}/chat"

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        shutil.rmtree(self.tmp_profile, ignore_errors=True)


@pytest.fixture(scope="module")
def local_web_server() -> Generator[str, None, None]:
    port = _find_free_port()
    server = http.server.HTTPServer(("127.0.0.1", port), _LocalChatbotHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


@pytest.fixture
def real_chrome(local_web_server: str) -> Generator[RealChromeProcess, None, None]:
    exe = _get_chromium_executable()
    if not exe:
        pytest.skip("Chromium browser binary not found on this machine for real CDP integration.")

    cdp_port = _find_free_port()
    tmp_profile = tempfile.mkdtemp(prefix="chatqa_cdp_profile_")
    initial_app_url = f"{local_web_server}/chat"

    args = [
        exe,
        f"--remote-debugging-port={cdp_port}",
        f"--user-data-dir={tmp_profile}",
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        initial_app_url,
    ]

    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Wait for CDP endpoint to be ready
    endpoint_ready = False
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/version", timeout=1) as resp:
                if resp.status == 200:
                    endpoint_ready = True
                    break
        except Exception:
            time.sleep(0.1)

    if not endpoint_ready:
        proc.terminate()
        shutil.rmtree(tmp_profile, ignore_errors=True)
        pytest.fail(f"Real Chromium failed to expose CDP endpoint on port {cdp_port}.")

    chrome_obj = RealChromeProcess(
        cdp_port=cdp_port,
        http_port=int(local_web_server.split(":")[-1]),
        tmp_profile=tmp_profile,
        proc=proc,
    )

    yield chrome_obj

    chrome_obj.close()


def _make_integration_scenario(
    scenario_id: str,
    cdp_url: str,
    target_url: str,
    max_actions: int = 10,
) -> QAScenario:
    return QAScenario(
        id=scenario_id,
        requirement_id="REQ-INT-01",
        objective="Verify real Chromium CDP integration",
        expected_behavior="Chatbot responds accurately to name submission.",
        persona=Persona(
            id="persona-int",
            name="Integration Tester",
            tone="polite",
            behavioral_traits=["direct"],
            known_facts={"full_name": "Jordan Lee"},
        ),
        goal="Submit full name to chatbot via CDP attachment.",
        requirements_text=["The chatbot must greet and accept full name."],
        test_data={"full_name": "Jordan Lee"},
        knowledge={"full_name": "Jordan Lee"},
        browser_mode="CDP_ATTACHED",
        cdp_url=cdp_url,
        max_actions=max_actions,
    )


# ---------------------------------------------------------------------------
# Phase 2 Real Chromium CDP Tests
# ---------------------------------------------------------------------------

def test_01_real_cdp_attachment_and_page_discovery(real_chrome: RealChromeProcess):
    """
    Items 1, 2, 3: Start real Chrome with CDP, attach ChatQA, discover existing context and page.
    """
    adapter = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
        bot_message_selector=".bot-msg",
    )
    adapter.start(
        browser_mode=BrowserMode.CDP_ATTACHED,
        cdp_url=real_chrome.cdp_url,
        preferred_url=real_chrome.app_url,
    )

    assert adapter.is_cdp_attached is True
    assert adapter._owns_browser is False
    assert adapter._owns_context is False
    assert adapter._owns_page is False

    # Page was discovered from real browser and matches application URL
    page = adapter.page
    assert page is not None
    assert real_chrome.app_url in page.url

    # External Chrome process is still running
    assert real_chrome.is_alive() is True

    adapter.stop()
    assert real_chrome.is_alive() is True


def test_02_real_cdp_cookies_and_session_state_accessible(real_chrome: RealChromeProcess):
    """
    Item 4: Verify existing cookies and localStorage session state in the external browser
    are preserved, accessible through the attached page, and remain intact across disconnect/reconnect.
    """
    adapter1 = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
    )
    adapter1.start(
        browser_mode=BrowserMode.CDP_ATTACHED,
        cdp_url=real_chrome.cdp_url,
        preferred_url=real_chrome.app_url,
    )

    # 1. Verify cookie accessible through attached browser context
    cookies1 = adapter1._context.cookies()
    auth_cookies1 = [c for c in cookies1 if c.get("name") == "qa_auth_token"]
    assert len(auth_cookies1) == 1
    assert auth_cookies1[0]["value"] == "AUTH-SECRET-XYZ-999"

    # 2. Verify localStorage accessible through attached page
    ls_val1 = adapter1.page.evaluate("() => localStorage.getItem('qa_session_token')")
    assert ls_val1 == "LOCAL-STORAGE-SESSION-789"

    # Mutate client-side localStorage during attached session
    adapter1.page.evaluate("() => localStorage.setItem('client_auth_state', 'VERIFIED_ACTIVE')")

    # 3. Disconnect adapter 1 (must NOT clear cookies or storage in external Chrome)
    adapter1.stop()
    assert real_chrome.is_alive() is True

    # 4. Reconnect with a new adapter instance to the same running browser
    adapter2 = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
    )
    adapter2.start(
        browser_mode=BrowserMode.CDP_ATTACHED,
        cdp_url=real_chrome.cdp_url,
        preferred_url=real_chrome.app_url,
    )

    # 5. Verify cookie remains intact
    cookies2 = adapter2._context.cookies()
    auth_cookies2 = [c for c in cookies2 if c.get("name") == "qa_auth_token"]
    assert len(auth_cookies2) == 1
    assert auth_cookies2[0]["value"] == "AUTH-SECRET-XYZ-999"

    # 6. Verify preexisting and mutated localStorage remain intact
    ls_val2 = adapter2.page.evaluate("() => localStorage.getItem('qa_session_token')")
    assert ls_val2 == "LOCAL-STORAGE-SESSION-789"

    ls_client = adapter2.page.evaluate("() => localStorage.getItem('client_auth_state')")
    assert ls_client == "VERIFIED_ACTIVE"

    adapter2.stop()
    assert real_chrome.is_alive() is True


def test_03_real_cdp_execute_controlled_interaction(real_chrome: RealChromeProcess, tmp_path: Path):
    """
    Item 5: Execute a controlled interaction on the real page through CDP attachment.
    """
    adapter = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
        bot_message_selector=".bot-msg",
    )
    observer = PageObserver()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Jordan Lee",
                "reasoning": "Provide name to chatbot",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "control_finish_pass",
                "verdict": "PASS",
                "reasoning": "Chatbot replied and accepted name.",
                "confidence": 0.95,
            },
        ]
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_integration_scenario(
        scenario_id="scen-real-interaction",
        cdp_url=real_chrome.cdp_url,
        target_url=real_chrome.app_url,
    )

    result = agent.run(scenario=scenario, target_url=real_chrome.app_url)

    assert result.stop_condition == StopCondition.PASS
    assert result.defects == []

    # Verify conversation history recorded the real bot reply from DOM
    bot_replies = [t.message for t in result.conversation_history if t.actor == "CHATBOT"]
    assert any("Jordan Lee" in r for r in bot_replies)

    # External Chrome process and window remain open
    assert real_chrome.is_alive() is True


def test_04_real_cdp_pause_resume_and_stop(real_chrome: RealChromeProcess, tmp_path: Path):
    """
    Items 6, 7, 8, 9:
    - Run agent in a controlled worker thread.
    - Pause it while execution is active.
    - Assert next action does NOT execute while paused.
    - Resume it and verify execution continues.
    - Request stop separately.
    - Verify execution stops at a valid lifecycle boundary.
    - Verify external Chrome remains alive and original tab remains open.
    """
    adapter = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
        bot_message_selector=".bot-msg",
    )
    observer = PageObserver()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Jordan Lee",
                "reasoning": "Step 1: Provide Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            },
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Step 2 Message",
                "reasoning": "Step 2: Should execute only after resume",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "provide_info",
                    "dialogue_state": "INTERACTING",
                    "intent": "continue_chat",
                    "question_type": "text",
                    "addressed_turn_id": 2,
                },
            },
            {
                "action": "control_finish_pass",
                "verdict": "PASS",
                "reasoning": "Step 3: Should not execute due to stop request",
                "confidence": 0.95,
            },
        ]
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        evidence_dir=str(tmp_path / "evidence"),
    )

    step1_send_done = threading.Event()
    step2_send_started = threading.Event()
    step2_send_done = threading.Event()

    orig_send = adapter.send_message

    def _instrumented_send(message: str, **kwargs: Any):
        if "Jordan Lee" in message:
            res = orig_send(message, **kwargs)
            step1_send_done.set()
            return res
        elif "Step 2" in message:
            step2_send_started.set()
            res = orig_send(message, **kwargs)
            step2_send_done.set()
            return res
        return orig_send(message, **kwargs)

    adapter.send_message = _instrumented_send

    scenario = _make_integration_scenario(
        scenario_id="scen-real-lifecycle",
        cdp_url=real_chrome.cdp_url,
        target_url=real_chrome.app_url,
        max_actions=5,
    )

    run_result = None

    def _worker():
        nonlocal run_result
        run_result = agent.run(scenario=scenario, target_url=real_chrome.app_url)

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    # 1. Wait until Step 1 send has executed on real Chrome
    assert step1_send_done.wait(timeout=15) is True

    # 2. Pause the agent while execution is active
    agent.pause()
    assert agent.is_paused is True

    # 3. Assert that the next action does NOT execute while paused:
    # Worker thread remains active (blocking in pause loop) and Step 2 send is not started
    assert worker_thread.is_alive() is True
    assert step2_send_started.wait(timeout=0.5) is False
    assert not step2_send_started.is_set()
    assert agent.is_paused is True

    # 4. Resume execution and verify execution continues
    agent.resume()
    assert agent.is_paused is False
    assert step2_send_started.wait(timeout=15) is True
    assert step2_send_done.wait(timeout=15) is True

    # 5. Request stop separately
    agent.request_stop()
    assert agent.is_stop_requested is True

    # 6. Verify execution stops at a valid lifecycle boundary
    worker_thread.join(timeout=15)
    assert not worker_thread.is_alive()

    assert run_result is not None
    assert run_result.stop_condition == StopCondition.BLOCKED
    assert "EXECUTION_STOPPED_BY_USER" in run_result.stop_reason

    # Verify Step 3 was never executed (only 2 user messages were sent)
    user_turns = [t for t in run_result.conversation_history if t.actor == "USER"]
    assert len(user_turns) == 2

    # 7. Verify external Chrome remains alive and original tab remains open
    assert real_chrome.is_alive() is True
    with urllib.request.urlopen(f"http://127.0.0.1:{real_chrome.cdp_port}/json/list", timeout=3) as resp:
        targets = json.loads(resp.read().decode())
    open_urls = [t.get("url") for t in targets if t.get("type") == "page"]
    assert any(real_chrome.app_url in u for u in open_urls)


def test_05_real_cdp_disconnect_and_reconnect_safely(real_chrome: RealChromeProcess):
    """
    Item 10: Disconnect from real Chrome via adapter.stop() and reconnect safely with a new adapter.
    """
    adapter1 = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
    )
    adapter1.start(
        browser_mode=BrowserMode.CDP_ATTACHED,
        cdp_url=real_chrome.cdp_url,
        preferred_url=real_chrome.app_url,
    )
    assert adapter1.is_cdp_attached is True
    # Disconnect adapter 1
    adapter1.stop()
    assert adapter1._browser is None

    # Original Chrome process MUST still be alive!
    assert real_chrome.is_alive() is True

    # Connect adapter 2 to the same running Chrome instance
    adapter2 = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
    )
    adapter2.start(
        browser_mode=BrowserMode.CDP_ATTACHED,
        cdp_url=real_chrome.cdp_url,
        preferred_url=real_chrome.app_url,
    )
    assert adapter2.is_cdp_attached is True
    assert real_chrome.app_url in adapter2.page.url

    adapter2.stop()
    assert real_chrome.is_alive() is True


def test_06_real_cdp_startup_failure_when_endpoint_unavailable(tmp_path: Path):
    """
    Item 11: Verify startup fails cleanly when CDP endpoint is unavailable (e.g. invalid port),
    reporting TARGET_UNREACHABLE without attempting to launch an isolated browser.
    """
    dead_port = _find_free_port()
    dead_cdp_url = f"http://127.0.0.1:{dead_port}"

    adapter = PlaywrightAdapter()
    observer = PageObserver()
    provider = MockProvider(canned_actions=[])

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_integration_scenario(
        scenario_id="scen-real-dead-cdp",
        cdp_url=dead_cdp_url,
        target_url="http://127.0.0.1:8000/chat",
    )

    with patch("playwright.sync_api.BrowserType.launch", autospec=True) as mock_launch:
        result = agent.run(scenario=scenario, target_url="http://127.0.0.1:8000/chat")

        assert result.stop_condition == StopCondition.TARGET_UNREACHABLE
        assert "CDP browser attachment failed" in result.stop_reason
        assert str(dead_port) in result.stop_reason

        # Proves isolated browser launch was NEVER attempted
        mock_launch.assert_not_called()

        # Proves no browser, context, or page was instantiated or retained
        assert adapter._browser is None
        assert adapter._context is None
        assert adapter._page is None


def test_07_real_cdp_unexpected_tab_closure_handling(real_chrome: RealChromeProcess, tmp_path: Path):
    """
    Item 12: Verify behavior when the attached tab closes unexpectedly during active execution.
    Must classify specifically as BROWSER_AUTOMATION_ERROR, create no target defects,
    must not classify as SESSION_EXPIRED_OR_CHAT_LOST, and external Chrome must remain alive.
    """
    adapter = PlaywrightAdapter(
        input_selector="#chat-input",
        send_btn_selector="#send-btn",
        bot_message_selector=".bot-msg",
    )
    observer = PageObserver()

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "target": "#chat-input",
                "input": "Jordan Lee",
                "reasoning": "Name",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "full_name",
                    "addressed_turn_id": 1,
                },
            }
        ]
    )

    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=adapter,
        page_observer=observer,
        evidence_dir=str(tmp_path / "evidence"),
    )

    scenario = _make_integration_scenario(
        scenario_id="scen-real-tab-closed",
        cdp_url=real_chrome.cdp_url,
        target_url=real_chrome.app_url,
    )

    # Ensure a background tab exists so external Chrome process does not exit on tab closure
    bg_req = urllib.request.Request(f"{real_chrome.cdp_url}/json/new?about:blank", method="PUT")
    with urllib.request.urlopen(bg_req, timeout=3) as resp:
        assert resp.status == 200

    send_entered_event = threading.Event()
    tab_closed_event = threading.Event()

    orig_send = adapter.send_message

    def _hooked_send(message: str, **kwargs: Any):
        # Signal that the agent is actively executing the send action
        send_entered_event.set()
        # Wait until the main thread has closed the tab via CDP HTTP API
        tab_closed_event.wait(timeout=10)
        return orig_send(message, **kwargs)

    adapter.send_message = _hooked_send

    run_result = None

    def _worker():
        nonlocal run_result
        run_result = agent.run(scenario=scenario, target_url=real_chrome.app_url)

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    # 1. Wait until agent has attached and entered active execution
    assert send_entered_event.wait(timeout=15) is True
    assert adapter.is_cdp_attached is True
    assert adapter.page is not None

    # 2. Close the attached tab via CDP HTTP API while the run is active
    with urllib.request.urlopen(f"{real_chrome.cdp_url}/json/list", timeout=3) as resp:
        targets = json.loads(resp.read().decode())
    chat_targets = [t for t in targets if real_chrome.app_url in t.get("url", "")]
    assert len(chat_targets) > 0
    target_id = chat_targets[0]["id"]
    with urllib.request.urlopen(f"{real_chrome.cdp_url}/json/close/{target_id}", timeout=3) as resp:
        assert resp.status == 200
    time.sleep(0.2)

    # 3. Allow execution to proceed on the closed page
    tab_closed_event.set()

    worker_thread.join(timeout=15)
    assert not worker_thread.is_alive()

    # 4. Assert specific classification: BROWSER_AUTOMATION_ERROR
    assert run_result is not None
    assert run_result.stop_condition == StopCondition.BROWSER_AUTOMATION_ERROR
    assert run_result.defects == []
    assert "SESSION_EXPIRED_OR_CHAT_LOST" not in (run_result.stop_reason or "")
    assert "crashed or closed unexpectedly" in (run_result.stop_reason or "")

    # 5. External Chrome process remains alive
    assert real_chrome.is_alive() is True
