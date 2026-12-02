# Human-in-the-Loop Safe CDP Browser Attachment (`BrowserMode.CDP_ATTACHED`)

ChatQA Pro supports an optional **Human-in-the-Loop CDP Attachment** mode (`BrowserMode.CDP_ATTACHED`) in addition to the default isolated browser mode (`BrowserMode.ISOLATED`).

In `CDP_ATTACHED` mode, a human QA operator manually launches Chrome with a remote debugging port, completes interactive authentication (including MFA, SSO, CAPTCHA, or multi-step phone verification) in an authorized QA environment, navigates to the chatbot screen, and then attaches ChatQA Pro to the already-open browser session.

---

## 1. Mandatory Safety Guarantees

1. **Never closes externally owned Chrome:** ChatQA Pro never calls `browser.close()`, `context.close()`, or `page.close()` on externally owned resources when `BrowserMode.CDP_ATTACHED` is active.
2. **Never creates a disposable browser context in attached mode:** `probe_in_disposable_context()` is skipped (`ATTACHED_SESSION_PROBE_SKIPPED`) so unauthenticated throwaway contexts are never opened.
3. **Never replays prior conversation turns into a fresh context:** Clean-context session replay (`SESSION_REPLAY_RECOVERY`) is bypassed (`ATTACHED_SESSION_REPLAY_SKIPPED`).
4. **Never navigates away from the user's open page during initial attachment:** Startup attaches directly to the existing page and skips initial `navigate(target_url)` and automated credential form injection (`authenticate_form()`).
5. **Never silently falls back to launching an isolated browser:** If `connect_over_cdp` fails or no usable non-blank page is open, ChatQA Pro raises an explicit error and halts safely.
6. **Authorized QA environments and synthetic test data only:** Never attach ChatQA Pro to production environments or sessions containing real patient/customer PII/PHI.

---

## 2. Step-by-Step Usage Guide

### Step 1: Launch a Dedicated Chrome Window with `--remote-debugging-port`

Launch Chrome using a dedicated temporary user profile directory and a local debugging port (for example, `127.0.0.1:9222`):

**Windows (PowerShell):**
```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" `
  --remote-debugging-port=9222 `
  --user-data-dir="$env:TEMP\chatqa-cdp-profile"
```

**macOS / Linux:**
```bash
google-chrome \
  --remote-debugging-port=9222 \
  --user-data-dir="/tmp/chatqa-cdp-profile"
```

### Step 2: Log In Manually and Open the Chatbot

1. In the newly opened Chrome window, navigate to your **authorized QA environment**.
2. Complete any required login steps (username/password, phone/SMS verification, SSO, MFA).
3. Open the page or tab where the target chatbot interface is visible and ready.

### Step 3: Configure the CDP Endpoint and Start ChatQA Pro in Attached Mode

Configure `browser_mode=BrowserMode.CDP_ATTACHED` and `cdp_url="http://127.0.0.1:9222"` on your `SessionConfig`, `QAScenario`, or `ExternalTargetSpecification`:

```python
from backend.app.domain.models.session import BrowserMode, SessionConfig
from backend.app.domain.models.scenario import QAScenario

# 1. Via SessionConfig
session_cfg = SessionConfig(
    browser_mode=BrowserMode.CDP_ATTACHED,
    cdp_url="http://127.0.0.1:9222",
)

# 2. Via QAScenario
scenario = QAScenario(
    id="scen-attached-qa-01",
    requirement_id="REQ-BOOKING-01",
    browser_mode="CDP_ATTACHED",
    cdp_url="http://127.0.0.1:9222",
    goal="Verify appointment booking flow with synthetic QA data.",
    requirements_text=["Chatbot must collect full name, preferred day, and confirm."],
    test_data={"full_name": "Alex Morgan", "day": "Monday"},
    persona=...,
)
```

When `agent.run(scenario=scenario, target_url="https://qa-app.example.test/chat", headless=False)` executes:
- `PlaywrightAdapter.start(browser_mode=BrowserMode.CDP_ATTACHED, cdp_url=...)` connects via `playwright.chromium.connect_over_cdp(cdp_url)`.
- It inspects `browser.contexts` and selects the existing authenticated context and the best non-blank application/chatbot page (preferring a tab matching `target_url` or containing chat UI elements over `about:blank` or `chrome://` tabs).
- It attaches console, network, WebSocket, and popup/new-tab listeners without clearing cookies, `localStorage`, `sessionStorage`, or service workers.

---

## 3. What Browser Resources ChatQA Pro May and May Not Modify

| Resource / Action | `BrowserMode.ISOLATED` (Default) | `BrowserMode.CDP_ATTACHED` |
|---|---|---|
| Launch / close browser (`chromium.launch` / `browser.close`) | Owned & managed by ChatQA | **Never called** (owned by human operator) |
| Create / close `BrowserContext` (`new_context` / `context.close`) | Owned & destroyed per scenario | **Never called** (reuses existing context) |
| Close tabs (`page.close`) | Owned & closed on teardown | **Never called** (all user tabs remain open) |
| Clear cookies, storage, service workers | Cleared on `close_context()` | **Never cleared** (`cookies_cleared=False`, `storage_cleared=False`) |
| Interact with active chatbot DOM (type, click, observe, screenshot) | Allowed | Allowed on the selected chatbot page |
| Switch active `_page` reference to a newly opened chat popup/tab | Allowed | Allowed (without closing the original launcher tab) |

---

## 4. Lifecycle Controls (Pause, Resume, Stop) and Safe Disconnection

During an attached run, the backend provides clean lifecycle primitives on `AutonomousQAAgent` and `PlaywrightAdapter`:

- `agent.pause()` / `agent.is_paused`: Pauses sending new messages before the next step or browser action while keeping the attached Chrome session intact.
- `agent.resume()`: Resumes scenario execution with existing conversation state and memory.
- `agent.request_stop()` / `agent.is_stop_requested`: Halts further actions cleanly with `StopCondition.BLOCKED` (`EXECUTION_STOPPED_BY_USER`), captures final evidence, and disconnects Playwright without closing Chrome.
- `adapter.stop()` / `adapter.close_context()`: Idempotently clears internal adapter references (`_page`, `_context`, `_browser`) and stops the local Playwright CDP client (`_playwright.stop()`), leaving the user's Chrome window, contexts, and tabs open.

---

## 5. Known CDP Attachment Limitations

1. **Pre-existing WebSocket connections created before attachment:**
   - Playwright's `page.on("websocket", ...)` and `window.WebSocket` wrapper (`_WS_INIT_SCRIPT`) instrument WebSockets opened *after* attachment or page evaluation. If the web application opened a persistent WebSocket before ChatQA Pro attached, frames on that pre-existing socket may only be observable through DOM updates, network requests, and console logs unless the socket reconnects.
2. **Disposable-context reproducibility probing is disabled:**
   - Because creating a fresh `BrowserContext` in CDP mode would lack the user's manual login state (or disturb the attached browser), `probe_in_disposable_context()` is intentionally skipped (`ATTACHED_SESSION_PROBE_SKIPPED`). Classification relies on retries on the active session only.
3. **Clean-context session replay is disabled:**
   - If the active chatbot session becomes wedged after multiple retries, ChatQA Pro will not create a new context or replay prior conversation turns (`ATTACHED_SESSION_REPLAY_SKIPPED`), halting safely as `CHATBOT_RUNTIME_ERROR`.
4. **Mid-run session expiry:**
   - If the authenticated session expires mid-run (the page transitions to a `LOGIN` screen or the chat input disappears and cannot be recovered after an earlier successful exchange), ChatQA Pro halts immediately as `StopCondition.BLOCKED` with reason `SESSION_EXPIRED_OR_CHAT_LOST` and does **not** report a false target chatbot defect.
