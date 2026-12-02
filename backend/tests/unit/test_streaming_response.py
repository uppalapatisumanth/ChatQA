"""
Unit tests for Milestone 13 Phase 3:
Universal Streaming Chat Response Detection.

Validates all 21 required test cases:
1. Instant response
2. Delayed initial response
3. Slowly streamed response
4. Rapidly streamed response
5. Text growth then stabilization
6. Typing indicator present then removed
7. DOM mutations settle after response
8. Response node replacement
9. No response timeout
10. Response never stabilizes
11. Typing indicator remains indefinitely
12. Latest chatbot message selected
13. Previous user message ignored
14. Iframe response
15. Nested iframe response
16. Open Shadow DOM response
17. Iframe inside Shadow DOM response
18. Configurable stability window
19. Backward compatibility with existing observe_response callers
20. Timeout does not produce PASS/FAIL
21. Structured result contains correct timing/state metadata
"""
import time
import pytest
from playwright.sync_api import sync_playwright

from backend.app.domain.models.conversation import (
    BotObservation,
    StreamingResponseConfig,
    StreamingResponseResult,
)
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def browser_context():
    """Shared headless browser instance for DOM and frame tests."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        yield browser
        browser.close()


@pytest.fixture
def page(browser_context):
    """Clean page per test."""
    pg = browser_context.new_page()
    yield pg
    pg.close()


@pytest.fixture
def adapter(page):
    """PlaywrightAdapter configured with test page."""
    ad = PlaywrightAdapter()
    ad._page = page
    return ad


# ─────────────────────────────────────────────────────────────────────────────
# 1. Instant response
# ─────────────────────────────────────────────────────────────────────────────

def test_instant_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot">Hello, how can I assist you today?</div>
                </div>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        initial_response_timeout=2.0,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert isinstance(res, StreamingResponseResult)
    assert res.is_complete is True
    assert res.timed_out is False
    assert res.text == "Hello, how can I assist you today?"
    assert res.initial_response_detected is True
    assert res.typing_indicator_present is False
    assert res.mutation_quiet is True
    assert res.error is None


# ─────────────────────────────────────────────────────────────────────────────
# 2. Delayed initial response
# ─────────────────────────────────────────────────────────────────────────────

def test_delayed_initial_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container"></div>
                <script>
                    setTimeout(() => {
                        const container = document.getElementById('chat-container');
                        const msg = document.createElement('div');
                        msg.className = 'message bot';
                        msg.innerText = 'Delayed greeting after server processing';
                        container.appendChild(msg);
                    }, 250);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        initial_response_timeout=2.0,
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.timed_out is False
    assert res.text == "Delayed greeting after server processing"
    assert res.initial_response_detected is True


# ─────────────────────────────────────────────────────────────────────────────
# 3. Slowly streamed response
# ─────────────────────────────────────────────────────────────────────────────

def test_slowly_streamed_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot" id="stream-box"></div>
                </div>
                <script>
                    const chunks = ["Your ", "return ", "request ", "is ", "approved."];
                    let idx = 0;
                    const box = document.getElementById('stream-box');
                    const interval = setInterval(() => {
                        if (idx < chunks.length) {
                            box.textContent += chunks[idx++];
                        } else {
                            clearInterval(interval);
                        }
                    }, 120);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        initial_response_timeout=2.0,
        stability_window=0.3,
        dom_quiet_window=0.05,
        poll_interval=0.05,
        max_total_timeout=5.0,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.timed_out is False
    assert res.text == "Your return request is approved."


# ─────────────────────────────────────────────────────────────────────────────
# 4. Rapidly streamed response
# ─────────────────────────────────────────────────────────────────────────────

def test_rapidly_streamed_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot" id="stream-fast"></div>
                </div>
                <script>
                    const words = ["Fast ", "streaming ", "tokens ", "rendered ", "instantly."];
                    let i = 0;
                    const box = document.getElementById('stream-fast');
                    const timer = setInterval(() => {
                        if (i < words.length) {
                            box.textContent += words[i++];
                        } else {
                            clearInterval(timer);
                        }
                    }, 30);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        initial_response_timeout=2.0,
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.03,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.timed_out is False
    assert res.text == "Fast streaming tokens rendered instantly."


# ─────────────────────────────────────────────────────────────────────────────
# 5. Text growth then stabilization
# ─────────────────────────────────────────────────────────────────────────────

def test_text_growth_then_stabilization(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot" id="msg">Initial</div>
                </div>
                <script>
                    setTimeout(() => {
                        document.getElementById('msg').innerText = "Initial partial";
                    }, 80);
                    setTimeout(() => {
                        document.getElementById('msg').innerText = "Initial partial growth finished.";
                    }, 200);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.25,
        dom_quiet_window=0.05,
        poll_interval=0.04,
        max_total_timeout=3.0,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.timed_out is False
    assert res.text == "Initial partial growth finished."
    assert res.stability_duration >= 0.2


# ─────────────────────────────────────────────────────────────────────────────
# 6. Typing indicator present then removed
# ─────────────────────────────────────────────────────────────────────────────

def test_typing_indicator_present_then_removed(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="typing-indicator" aria-busy="true">Typing...</div>
                </div>
                <script>
                    setTimeout(() => {
                        const container = document.getElementById('chat-container');
                        const typing = container.querySelector('.typing-indicator');
                        if (typing) container.removeChild(typing);
                        const msg = document.createElement('div');
                        msg.className = 'message bot';
                        msg.innerText = 'Answer after typing cleared.';
                        container.appendChild(msg);
                    }, 250);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        initial_response_timeout=2.0,
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.timed_out is False
    assert res.text == "Answer after typing cleared."
    assert res.typing_indicator_present is False


# ─────────────────────────────────────────────────────────────────────────────
# 7. DOM mutations settle after response
# ─────────────────────────────────────────────────────────────────────────────

def test_dom_mutations_settle_after_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot">Settled response message</div>
                    <span id="aux"></span>
                </div>
                <script>
                    let c = 0;
                    const aux = document.getElementById('aux');
                    const inv = setInterval(() => {
                        aux.innerText = 'tick ' + (c++);
                        if (c >= 4) clearInterval(inv);
                    }, 40);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.15,
        dom_quiet_window=0.25,
        poll_interval=0.04,
        max_total_timeout=3.0,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.text == "Settled response message"
    assert res.mutation_quiet is True


# ─────────────────────────────────────────────────────────────────────────────
# 8. Response node replacement
# ─────────────────────────────────────────────────────────────────────────────

def test_response_node_replacement(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot" id="draft-node">Draft answer</div>
                </div>
                <script>
                    setTimeout(() => {
                        const container = document.getElementById('chat-container');
                        container.innerHTML = '<div class="message bot" id="final-node">Replaced final answer</div>';
                    }, 150);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        initial_response_timeout=2.0,
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.04,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.timed_out is False
    assert res.text == "Replaced final answer"


# ─────────────────────────────────────────────────────────────────────────────
# 9. No response timeout
# ─────────────────────────────────────────────────────────────────────────────

def test_no_response_timeout(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container"></div>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        initial_response_timeout=0.3,
        max_total_timeout=0.5,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is False
    assert res.timed_out is True
    assert res.initial_response_detected is False
    assert "Timeout waiting for chatbot initial response" in res.error


# ─────────────────────────────────────────────────────────────────────────────
# 10. Response never stabilizes
# ─────────────────────────────────────────────────────────────────────────────

def test_response_never_stabilizes(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot" id="infinite-stream">Stream 0</div>
                </div>
                <script>
                    let count = 1;
                    setInterval(() => {
                        document.getElementById('infinite-stream').innerText = 'Stream ' + (count++);
                    }, 40);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.3,
        max_total_timeout=0.6,
        poll_interval=0.04,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is False
    assert res.timed_out is True
    assert res.initial_response_detected is True
    assert "Timeout:" in res.error and ("did not stabilize" in res.error or "did not settle" in res.error)


# ─────────────────────────────────────────────────────────────────────────────
# 11. Typing indicator remains indefinitely
# ─────────────────────────────────────────────────────────────────────────────

def test_typing_indicator_remains_indefinitely(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot">Partial text</div>
                    <div class="typing-indicator" aria-busy="true">Loading...</div>
                </div>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.2,
        max_total_timeout=0.5,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is False
    assert res.timed_out is True
    assert res.typing_indicator_present is True
    assert "typing indicator remained active" in res.error


# ─────────────────────────────────────────────────────────────────────────────
# 12. Latest chatbot message selected
# ─────────────────────────────────────────────────────────────────────────────

def test_latest_chatbot_message_selected(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot">Greeting message</div>
                    <div class="message user">User query 1</div>
                    <div class="message bot">Answer to query 1</div>
                    <div class="message user">User query 2</div>
                    <div class="message bot">Latest answer to query 2</div>
                </div>
            </body>
        </html>
    """)
    # Adapter previously observed 2 bot messages
    adapter._last_bot_message_count = 2
    adapter._last_observed_text = "Answer to query 1"

    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.text == "Latest answer to query 2"


# ─────────────────────────────────────────────────────────────────────────────
# 13. Previous user message ignored
# ─────────────────────────────────────────────────────────────────────────────

def test_previous_user_message_ignored(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message user">My private confidential request details</div>
                    <div class="message bot">Chatbot acknowledgment and solution</div>
                </div>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.text == "Chatbot acknowledgment and solution"
    assert "My private confidential request details" not in res.text


# ─────────────────────────────────────────────────────────────────────────────
# 14. Iframe response
# ─────────────────────────────────────────────────────────────────────────────

def test_iframe_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <iframe id="chat-frame" srcdoc="
                    <html>
                        <body>
                            <div id='chat-container'>
                                <div class='message bot'>Response rendered inside iframe</div>
                            </div>
                        </body>
                    </html>
                "></iframe>
            </body>
        </html>
    """)
    page.wait_for_selector("#chat-frame")
    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.text == "Response rendered inside iframe"
    assert res.frame_depth >= 1


# ─────────────────────────────────────────────────────────────────────────────
# 15. Nested iframe response
# ─────────────────────────────────────────────────────────────────────────────

def test_nested_iframe_response(adapter, page):
    nested_inner = """
        <html>
            <body>
                <div id='chat-container'>
                    <div class='message bot'>Response rendered inside nested iframe level 2</div>
                </div>
            </body>
        </html>
    """.replace('"', '&quot;')

    middle_frame = f"""
        <html>
            <body>
                <iframe id='inner-frame' srcdoc="{nested_inner}"></iframe>
            </body>
        </html>
    """.replace('"', '&quot;')

    page.set_content(f"""
        <html>
            <body>
                <iframe id='outer-frame' srcdoc="{middle_frame}"></iframe>
            </body>
        </html>
    """)
    page.wait_for_selector("#outer-frame")

    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.text == "Response rendered inside nested iframe level 2"
    assert res.frame_depth == 2


# ─────────────────────────────────────────────────────────────────────────────
# 16. Open Shadow DOM response
# ─────────────────────────────────────────────────────────────────────────────

def test_open_shadow_dom_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="shadow-host"></div>
                <script>
                    const host = document.getElementById('shadow-host');
                    const shadow = host.attachShadow({mode: 'open'});
                    shadow.innerHTML = `
                        <div id="chat-container">
                            <div class="message bot">Streamed message inside open Shadow DOM</div>
                        </div>
                    `;
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.text == "Streamed message inside open Shadow DOM"
    assert res.shadow_depth >= 1


# ─────────────────────────────────────────────────────────────────────────────
# 17. Iframe inside Shadow DOM response
# ─────────────────────────────────────────────────────────────────────────────

def test_iframe_inside_shadow_dom_response(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="shadow-host"></div>
                <script>
                    const host = document.getElementById('shadow-host');
                    const shadow = host.attachShadow({mode: 'open'});
                    const iframe = document.createElement('iframe');
                    iframe.id = 'shadow-iframe';
                    iframe.srcdoc = `
                        <html>
                            <body>
                                <div id="chat-container">
                                    <div class="message bot">Message from iframe nested in shadow DOM</div>
                                </div>
                            </body>
                        </html>
                    `;
                    shadow.appendChild(iframe);
                </script>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert res.is_complete is True
    assert res.text == "Message from iframe nested in shadow DOM"
    assert res.frame_depth >= 1


# ─────────────────────────────────────────────────────────────────────────────
# 18. Configurable stability window
# ─────────────────────────────────────────────────────────────────────────────

def test_configurable_stability_window(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot">Timing test message</div>
                </div>
            </body>
        </html>
    """)
    cfg_fast = StreamingResponseConfig(
        stability_window=0.15,
        dom_quiet_window=0.05,
        poll_interval=0.03,
    )
    t0 = time.time()
    res_fast = adapter.observe_response(config=cfg_fast)
    dur_fast = time.time() - t0

    adapter._last_bot_message_count = 0
    adapter._last_observed_text = ""

    cfg_slow = StreamingResponseConfig(
        stability_window=0.45,
        dom_quiet_window=0.05,
        poll_interval=0.03,
    )
    t1 = time.time()
    res_slow = adapter.observe_response(config=cfg_slow)
    dur_slow = time.time() - t1

    assert res_fast.is_complete is True
    assert res_slow.is_complete is True
    assert dur_slow > dur_fast


# ─────────────────────────────────────────────────────────────────────────────
# 19. Backward compatibility with existing observe_response callers
# ─────────────────────────────────────────────────────────────────────────────

def test_backward_compatibility_with_existing_observe_response_callers(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot">Legacy caller observation</div>
                </div>
            </body>
        </html>
    """)
    obs = adapter.observe_response(timeout_seconds=5.0)

    assert isinstance(obs, BotObservation)
    assert obs.text == "Legacy caller observation"
    assert obs.is_typing is False
    assert obs.error is None
    assert obs.timestamp != ""
    assert obs.dom_snapshot is not None


# ─────────────────────────────────────────────────────────────────────────────
# 20. Timeout does not produce PASS/FAIL
# ─────────────────────────────────────────────────────────────────────────────

def test_timeout_does_not_produce_pass_fail(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container"></div>
            </body>
        </html>
    """)
    res = adapter.observe_response(timeout_seconds=0.2)

    assert res.is_complete is False
    assert res.timed_out is True
    assert res.error is not None
    assert "PASS" not in str(res.error)
    assert "FAIL" not in str(res.error)
    assert not hasattr(res, "verdict") or getattr(res, "verdict") is None


# ─────────────────────────────────────────────────────────────────────────────
# 21. Structured result contains correct timing/state metadata
# ─────────────────────────────────────────────────────────────────────────────

def test_structured_result_contains_correct_timing_state_metadata(adapter, page):
    page.set_content("""
        <html>
            <body>
                <div id="chat-container">
                    <div class="message bot">Metadata verification test</div>
                </div>
            </body>
        </html>
    """)
    config = StreamingResponseConfig(
        stability_window=0.2,
        dom_quiet_window=0.05,
        poll_interval=0.05,
    )
    res = adapter.observe_response(config=config)

    assert isinstance(res, StreamingResponseResult)
    assert res.is_complete is True
    assert res.timed_out is False
    assert isinstance(res.elapsed_seconds, float)
    assert res.elapsed_seconds >= 0.15
    assert isinstance(res.stability_duration, float)
    assert res.stability_duration >= 0.15
    assert res.initial_response_detected is True
    assert res.typing_indicator_present is False
    assert res.mutation_quiet is True
    assert res.frame_depth == 0
    assert res.shadow_depth == 0
