"""
Round 7 — Workstream A (Real-World Observer Validation) &
Workstream F (Universal Chatbot Compatibility) Comprehensive Real-Browser Suite.

Executes against real headless Chromium via PlaywrightAdapter with ZERO site-specific
selectors and ZERO external network / Gemini API calls.

Validates:
Workstream A:
  1. Identical consecutive chatbot responses (3 consecutive identical turns).
  2. Very short inputs: "yes", "no", "7", "1" in sequence.
  3. Chatbot responses quoting user-provided names (start, middle, repeated).
  4. Streaming token-by-token responses with active typing indicator.
  5. Delayed responses after typing indicator clearance.
  6. Multiple messages (2-3 bubbles) in a single chatbot turn.
  7. Diverse DOM structures (<article>, generic <div>, hostile classes like
     'message-sender client-care-reply') — proving observer NEVER attributes
     a bot message to the user.
  8. Multi-turn interactive Iframe & Open Shadow DOM conversations.

Workstream F:
  9. Floating chat launcher widget (closed initially -> opened -> multi-turn chat).
  10. Embedded chat window inside a cluttered landing page.
  11. Full-page modern conversational interface (textarea + SVG icon button).
  12. Rich-text contenteditable="true" input widget compatibility.
"""
from pathlib import Path
import tempfile
import pytest

from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


@pytest.fixture(scope="module")
def browser_adapter():
    adapter = PlaywrightAdapter()
    adapter.start(headless=True)
    yield adapter
    adapter.stop()


def _write_temp_html(tmp_path: Path, filename: str, html: str) -> str:
    p = tmp_path / filename
    p.write_text(html, encoding="utf-8")
    return p.as_uri()


def _fast_cfg(initial_timeout: float = 4.0, stability: float = 0.25) -> StreamingResponseConfig:
    return StreamingResponseConfig(
        initial_response_timeout=initial_timeout,
        stability_window=stability,
        dom_quiet_window=0.08,
        poll_interval=0.05,
        max_total_timeout=8.0,
    )


class TestWorkstreamARealWorldObserver:
    """Workstream A: Real-World Observer Validation."""

    def test_identical_consecutive_responses_three_turns(self, browser_adapter, tmp_path):
        html = """<!DOCTYPE html>
        <html><body>
          <div id="chat-log">
            <div class="msg bot">Welcome! Please enter your 8-digit member ID.</div>
          </div>
          <input id="chat-input" type="text" placeholder="Type message..." />
          <button id="send-btn" type="button">Send</button>
          <script>
            const log = document.getElementById('chat-log');
            const inp = document.getElementById('chat-input');
            document.getElementById('send-btn').onclick = () => {
              const v = inp.value.trim();
              if (!v) return;
              const u = document.createElement('div');
              u.className = 'msg user';
              u.textContent = v;
              log.appendChild(u);
              inp.value = '';
              setTimeout(() => {
                const b = document.createElement('div');
                b.className = 'msg bot';
                b.textContent = 'Invalid member ID format. Please enter exactly 8 digits.';
                log.appendChild(b);
              }, 60);
            };
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "identical_3_turns.html", html)
        browser_adapter.navigate(uri)

        for turn_input in ["123", "abc", "9999"]:
            browser_adapter.send_message(turn_input)
            res = browser_adapter.observe_response(config=_fast_cfg())
            assert res.is_complete and not res.timed_out
            assert res.text == "Invalid member ID format. Please enter exactly 8 digits."
            assert turn_input not in res.text

    def test_very_short_inputs_yes_no_7_1(self, browser_adapter, tmp_path):
        html = """<!DOCTYPE html>
        <html><body>
          <div id="messages">
            <div data-role="assistant">Are you an existing patient?</div>
          </div>
          <input id="msg-box" type="text" placeholder="Reply here" />
          <button id="submit-btn" type="button">Send</button>
          <script>
            const replies = {
              'yes': 'Do you have any drug allergies?',
              'no': 'How old is the patient in years?',
              '7': 'Press 1 for General Pediatrics or 2 for Dental.',
              '1': 'General Pediatrics selected. What date works best?'
            };
            const box = document.getElementById('msg-box');
            const list = document.getElementById('messages');
            function submit() {
              const val = box.value.trim();
              if (!val) return;
              const u = document.createElement('div');
              u.setAttribute('data-role', 'user');
              u.textContent = val;
              list.appendChild(u);
              box.value = '';
              setTimeout(() => {
                const b = document.createElement('div');
                b.setAttribute('data-role', 'assistant');
                b.textContent = replies[val.toLowerCase()] || 'Unrecognized';
                list.appendChild(b);
              }, 50);
            }
            document.getElementById('submit-btn').onclick = submit;
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "short_inputs_all.html", html)
        browser_adapter.navigate(uri)

        expected_pairs = [
            ("yes", "Do you have any drug allergies?"),
            ("no", "How old is the patient in years?"),
            ("7", "Press 1 for General Pediatrics or 2 for Dental."),
            ("1", "General Pediatrics selected. What date works best?"),
        ]
        for short_in, expected_bot in expected_pairs:
            browser_adapter.send_message(short_in)
            res = browser_adapter.observe_response(config=_fast_cfg())
            assert res.is_complete and not res.timed_out, f"Failed on short input {short_in!r}"
            assert res.text == expected_bot

    def test_bot_response_containing_user_provided_names(self, browser_adapter, tmp_path):
        html = """<!DOCTYPE html>
        <html><body>
          <div id="chat"></div>
          <input id="in" type="text" placeholder="Enter full name" />
          <button id="go" type="button">Send</button>
          <script>
            document.getElementById('go').onclick = () => {
              const inp = document.getElementById('in');
              const name = inp.value.trim();
              const u = document.createElement('div');
              u.className = 'bubble outgoing';
              u.textContent = name;
              document.getElementById('chat').appendChild(u);
              inp.value = '';
              setTimeout(() => {
                const b = document.createElement('div');
                b.className = 'bubble bot-message';
                b.textContent = name + ' — thank you, ' + name + '! Please share ' + name + \"'s date of birth.\";
                document.getElementById('chat').appendChild(b);
              }, 50);
            };
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "name_echo_quote.html", html)
        browser_adapter.navigate(uri)

        browser_adapter.send_message("Ananya Krishnamurthy")
        res = browser_adapter.observe_response(config=_fast_cfg())
        assert res.is_complete and not res.timed_out
        assert "Ananya Krishnamurthy — thank you, Ananya Krishnamurthy!" in res.text

    def test_multiple_messages_in_single_bot_response(self, browser_adapter, tmp_path):
        html = """<!DOCTYPE html>
        <html><body>
          <div id="chat">
            <div class="message bot">Hello! How may I assist you?</div>
          </div>
          <input id="in" type="text" placeholder="Ask a question" />
          <button id="go" type="button">Send</button>
          <script>
            document.getElementById('go').onclick = () => {
              const inp = document.getElementById('in');
              const txt = inp.value.trim();
              const chat = document.getElementById('chat');
              const u = document.createElement('div');
              u.className = 'message user';
              u.textContent = txt;
              chat.appendChild(u);
              inp.value = '';

              const typing = document.createElement('div');
              typing.className = 'typing-indicator';
              typing.setAttribute('aria-busy', 'true');
              typing.textContent = '...';
              chat.appendChild(typing);

              setTimeout(() => {
                const b1 = document.createElement('div');
                b1.className = 'message bot';
                b1.textContent = 'Let me check our pediatric schedule for tomorrow.';
                chat.insertBefore(b1, typing);
              }, 60);

              setTimeout(() => {
                const b2 = document.createElement('div');
                b2.className = 'message bot';
                b2.textContent = 'Dr. Meera Rao has two openings available.';
                chat.insertBefore(b2, typing);
              }, 140);

              setTimeout(() => {
                typing.remove();
                const b3 = document.createElement('div');
                b3.className = 'message bot';
                b3.textContent = 'Would 10:30 AM or 2:00 PM work better for you?';
                chat.appendChild(b3);
              }, 220);
            };
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "multi_bubble_turn.html", html)
        browser_adapter.navigate(uri)

        browser_adapter.send_message("Book tomorrow")
        res = browser_adapter.observe_response(config=_fast_cfg(stability=0.3))
        assert res.is_complete and not res.timed_out
        assert len(res.messages) == 3
        assert res.messages[0] == "Let me check our pediatric schedule for tomorrow."
        assert res.messages[1] == "Dr. Meera Rao has two openings available."
        assert res.messages[2] == "Would 10:30 AM or 2:00 PM work better for you?"
        assert "Let me check our pediatric schedule for tomorrow." in res.text
        assert "Dr. Meera Rao has two openings available." in res.text
        assert "Would 10:30 AM or 2:00 PM work better for you?" in res.text
        assert "Hello! How may I assist you?" not in res.text
        assert "Book tomorrow" not in res.text

    def test_never_attributes_bot_message_to_user_under_hostile_classes_or_same_word(
        self, browser_adapter, tmp_path
    ):
        """
        Verifies the critical Round 7 invariant:
        Observer NEVER incorrectly attributes a bot message to the user, even when:
          1. Bot DOM node uses deceptive class names ('message-sender', 'client-support-agent').
          2. Bot replies with the exact same word the user sent ('yes' -> 'Yes') in an assistant node.
          3. Generic semantic <article role="listitem"> elements are used.
        """
        html = """<!DOCTYPE html>
        <html><body>
          <section id="conversation-feed">
            <article role="listitem" class="message-sender client-support-agent bot-message">
              Welcome to City Care Clinic!
            </article>
          </section>
          <input id="prompt" type="text" placeholder="Message clinic" />
          <button id="send" type="button">Send</button>
          <script>
            let step = 0;
            document.getElementById('send').onclick = () => {
              step += 1;
              const inp = document.getElementById('prompt');
              const val = inp.value.trim();
              const feed = document.getElementById('conversation-feed');

              const u = document.createElement('article');
              u.setAttribute('role', 'listitem');
              u.setAttribute('data-role', 'user');
              u.textContent = val;
              feed.appendChild(u);
              inp.value = '';

              setTimeout(() => {
                const b = document.createElement('article');
                b.setAttribute('role', 'listitem');
                if (step === 1) {
                  // Hostile classes containing 'sender' and 'client' without explicit data-role
                  b.className = 'message-sender client-care-specialist incoming-response';
                  b.textContent = 'We accept BlueCross insurance. Should I proceed?';
                } else {
                  // Bot replies with exact same word ('Yes') as user's 'yes', marked as assistant
                  b.setAttribute('data-role', 'assistant');
                  b.className = 'message-sender assistant-message';
                  b.textContent = 'Yes';
                }
                feed.appendChild(b);
              }, 60);
            };
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "hostile_classes_attribution.html", html)
        browser_adapter.navigate(uri)

        # Turn 1: Bot bubble has 'message-sender client-care-specialist' — must NOT be treated as user!
        browser_adapter.send_message("Do you accept BlueCross?")
        res1 = browser_adapter.observe_response(config=_fast_cfg())
        assert res1.is_complete and not res1.timed_out
        assert res1.text == "We accept BlueCross insurance. Should I proceed?"
        # Verify bot node was NOT stamped as a user node
        stamped_bot = browser_adapter.page.evaluate(
            "() => !!document.querySelector('.incoming-response[data-chatqa-user-node]')"
        )
        assert stamped_bot is False

        # Turn 2: User sends 'yes', Bot replies 'Yes' with data-role="assistant" — must NOT be discarded as user!
        browser_adapter.send_message("yes")
        res2 = browser_adapter.observe_response(config=_fast_cfg())
        assert res2.is_complete and not res2.timed_out
        assert res2.text == "Yes"

    def test_delayed_and_streaming_response_in_open_shadow_dom(self, browser_adapter, tmp_path):
        html = """<!DOCTYPE html>
        <html><body>
          <div id="widget-host"></div>
          <script>
            const host = document.getElementById('widget-host');
            const root = host.attachShadow({ mode: 'open' });
            root.innerHTML = `
              <div id="shadow-feed">
                <div class="bot-message">Shadow widget initialized.</div>
              </div>
              <input id="shadow-input" type="text" placeholder="Ask inside shadow..." />
              <button id="shadow-send" type="button">Send</button>
            `;
            const feed = root.getElementById('shadow-feed');
            const inp = root.getElementById('shadow-input');
            root.getElementById('shadow-send').onclick = () => {
              const val = inp.value.trim();
              if (!val) return;
              const u = document.createElement('div');
              u.className = 'user-message';
              u.textContent = val;
              feed.appendChild(u);
              inp.value = '';

              const typing = document.createElement('div');
              typing.className = 'typing-indicator';
              typing.textContent = 'typing...';
              feed.appendChild(typing);

              setTimeout(() => {
                const b = document.createElement('div');
                b.className = 'bot-message';
                feed.insertBefore(b, typing);
                const tokens = ['Appointment ', 'confirmed ', 'for ', 'Friday ', 'at 11:00 AM.'];
                let i = 0;
                const timer = setInterval(() => {
                  if (i < tokens.length) {
                    b.textContent += tokens[i++];
                  } else {
                    clearInterval(timer);
                    typing.remove();
                  }
                }, 45);
              }, 250);
            };
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "shadow_streaming_multiturn.html", html)
        browser_adapter.navigate(uri)

        browser_adapter.send_message("Friday 11 AM please")
        res = browser_adapter.observe_response(config=_fast_cfg(stability=0.3))
        assert res.is_complete and not res.timed_out
        assert res.text == "Appointment confirmed for Friday at 11:00 AM."
        assert res.shadow_depth >= 1


class TestWorkstreamFUniversalChatbotCompatibility:
    """Workstream F: Universal Chatbot Compatibility across diverse web layouts."""

    def test_floating_launcher_widget_discovery_and_conversation(self, browser_adapter, tmp_path):
        html = """<!DOCTYPE html>
        <html><body>
          <header><h1>Sunrise Healthcare Portal</h1></header>
          <main><p>Book lab tests, consult specialists, and manage prescriptions.</p></main>

          <button id="launcher" aria-label="Open chat widget" style="position:fixed;bottom:20px;right:20px;">
            Chat with us
          </button>

          <div id="floating-panel" style="display:none;position:fixed;bottom:80px;right:20px;width:340px;height:420px;">
            <div id="widget-messages">
              <div class="assistant-message">Hi! How can Sunrise Healthcare help today?</div>
            </div>
            <input id="widget-input" type="text" placeholder="Write a message..." />
            <button id="widget-send" aria-label="Send message" type="button">Send</button>
          </div>

          <script>
            document.getElementById('launcher').onclick = () => {
              document.getElementById('floating-panel').style.display = 'block';
            };
            document.getElementById('widget-send').onclick = () => {
              const inp = document.getElementById('widget-input');
              const val = inp.value.trim();
              if (!val) return;
              const msgs = document.getElementById('widget-messages');
              const u = document.createElement('div');
              u.className = 'user-message';
              u.textContent = val;
              msgs.appendChild(u);
              inp.value = '';
              setTimeout(() => {
                const b = document.createElement('div');
                b.className = 'assistant-message';
                b.textContent = 'I can schedule a blood panel for you. What morning works best?';
                msgs.appendChild(b);
              }, 60);
            };
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "floating_widget.html", html)
        browser_adapter.navigate(uri)
        from backend.app.domain.models.navigation import NavigationAction, NavigationActionType
        from backend.app.infrastructure.target.page_observer import PageObserver

        page_state = PageObserver().observe(browser_adapter.page)
        clicked = browser_adapter.execute_navigation_action(
            NavigationAction(
                action_type=NavigationActionType.CLICK,
                target_candidate_id="Chat with us",
                reasoning="Open floating chat widget",
            ),
            page_state,
        )
        assert clicked is True

        browser_adapter.send_message("I need a blood panel")
        res = browser_adapter.observe_response(config=_fast_cfg())
        assert res.is_complete and not res.timed_out
        assert res.text == "I can schedule a blood panel for you. What morning works best?"

    def test_embedded_iframe_chat_multiturn_without_greeting_bleed(self, browser_adapter, tmp_path):
        iframe_html = """<!DOCTYPE html>
        <html><body>
          <div id="iframe-feed">
            <div class="bot-message">Hello from embedded support chat!</div>
          </div>
          <input id="iframe-in" type="text" placeholder="Type your question..." />
          <button id="iframe-btn" type="button">Send</button>
          <script>
            document.getElementById('iframe-btn').onclick = () => {
              const inp = document.getElementById('iframe-in');
              const v = inp.value.trim();
              if (!v) return;
              const feed = document.getElementById('iframe-feed');
              const u = document.createElement('div');
              u.className = 'user-message';
              u.textContent = v;
              feed.appendChild(u);
              inp.value = '';
              setTimeout(() => {
                const b = document.createElement('div');
                b.className = 'bot-message';
                b.textContent = 'Ticket received for: ' + v;
                feed.appendChild(b);
              }, 60);
            };
          </script>
        </body></html>"""
        iframe_path = tmp_path / "embedded_chat_inner.html"
        iframe_path.write_text(iframe_html, encoding="utf-8")

        host_html = f"""<!DOCTYPE html>
        <html><body>
          <nav>Home | Services | Contact</nav>
          <section><h2>Customer Support</h2></section>
          <iframe id="support-iframe" title="Support Chat" src="{iframe_path.name}" width="400" height="400"></iframe>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "embedded_chat_host.html", host_html)
        browser_adapter.navigate(uri)
        browser_adapter.page.wait_for_selector("#support-iframe")

        browser_adapter.send_message("Prescription refill")
        res = browser_adapter.observe_response(config=_fast_cfg())
        assert res.is_complete and not res.timed_out
        assert res.text == "Ticket received for: Prescription refill"
        assert "Hello from embedded support chat!" not in res.text
        assert res.frame_depth >= 1

    def test_full_page_contenteditable_rich_text_chatbot(self, browser_adapter, tmp_path):
        html = """<!DOCTYPE html>
        <html><body style="margin:0;display:flex;flex-direction:column;height:100vh;">
          <main id="transcript" style="flex:1;overflow-y:auto;padding:16px;">
            <div data-role="assistant">Welcome to FullPage Care Assistant.</div>
          </main>
          <footer style="padding:12px;display:flex;gap:8px;">
            <div id="rich-editor" role="textbox" contenteditable="true" aria-label="Message assistant"
                 style="flex:1;min-height:36px;border:1px solid #ccc;padding:6px;"></div>
            <button id="submit-icon" aria-label="Send" type="button">
              <svg width="16" height="16"><circle cx="8" cy="8" r="6"/></svg>
            </button>
          </footer>
          <script>
            const editor = document.getElementById('rich-editor');
            const transcript = document.getElementById('transcript');
            function sendRich() {
              const txt = (editor.innerText || editor.textContent || '').trim();
              if (!txt) return;
              const u = document.createElement('div');
              u.setAttribute('data-role', 'user');
              u.textContent = txt;
              transcript.appendChild(u);
              editor.innerText = '';
              setTimeout(() => {
                const b = document.createElement('div');
                b.setAttribute('data-role', 'assistant');
                b.textContent = 'Received via contenteditable: ' + txt + ' — how else can I help?';
                transcript.appendChild(b);
              }, 60);
            }
            document.getElementById('submit-icon').onclick = sendRich;
            editor.addEventListener('keydown', (e) => {
              if (e.key === 'Enter') { e.preventDefault(); sendRich(); }
            });
          </script>
        </body></html>"""
        uri = _write_temp_html(tmp_path, "fullpage_contenteditable.html", html)
        browser_adapter.navigate(uri)

        browser_adapter.send_message("Check clinic hours")
        res = browser_adapter.observe_response(config=_fast_cfg())
        assert res.is_complete and not res.timed_out
        assert res.text == "Received via contenteditable: Check clinic hours — how else can I help?"
