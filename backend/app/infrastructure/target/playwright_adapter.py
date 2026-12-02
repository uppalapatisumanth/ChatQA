import datetime
from pathlib import Path
import time
import logging
from typing import Optional, Any, Dict, List, Set, Tuple
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, Browser, BrowserContext, Page, Playwright
from backend.app.domain.models.session import (
    AuthMode,
    BrowserMode,
    SessionConfig,
    SessionContext,
    SessionTeardownResult,
    sanitize_cdp_endpoint_url,
    validate_cdp_endpoint_url,
)

logger = logging.getLogger(__name__)
from backend.app.domain.models.conversation import (
    BotObservation,
    StreamingResponseConfig,
    StreamingResponseResult,
)
from backend.app.domain.models.navigation import (
    NavigationAction,
    NavigationActionType,
    PageState,
    UIElementCandidate,
    ResolutionTier,
    TargetResolutionResult,
)
from backend.app.infrastructure.target.base import TargetAdapter

_WS_INIT_SCRIPT = """
(function() {
    if (window.__chatqa_ws_instrumented) return;
    window.__chatqa_ws_instrumented = true;
    window.__chatqa_tracked_ws = [];
    window.__chatqa_ws_error_frames = [];
    window.__chatqa_last_ws_activity = Date.now();
    const OrigWS = window.WebSocket;
    if (!OrigWS) return;
    function _isWsErrorPayload(raw) {
        if (typeof raw !== 'string') return false;
        const s = raw.trim();
        if (!s) return false;
        try {
            const obj = JSON.parse(s);
            if (obj && typeof obj === 'object') {
                const t = String(obj.type || obj.event || obj.kind || '').toLowerCase();
                if (t === 'error' || t === 'err' || t === 'fatal' || t === 'exception') return true;
                if (obj.error !== undefined && obj.error !== null && obj.error !== false && obj.error !== '') return true;
                const st = Number(obj.status || obj.statusCode || obj.code || 0);
                if (st >= 400 && st < 600) return true;
            }
        } catch (e) {}
        return false;
    }
    function ChatQAWebSocket(url, protocols) {
        const ws = protocols !== undefined ? new OrigWS(url, protocols) : new OrigWS(url);
        try {
            window.__chatqa_tracked_ws.push(ws);
            window.__chatqa_last_ws_activity = Date.now();
            const touch = () => { window.__chatqa_last_ws_activity = Date.now(); };
            ws.addEventListener('open', touch);
            ws.addEventListener('message', function(ev) {
                touch();
                try {
                    if (ev && _isWsErrorPayload(ev.data)) {
                        window.__chatqa_ws_error_frames.push({
                            payload: String(ev.data).slice(0, 500),
                            time: Date.now()
                        });
                    }
                } catch (e) {}
            });
            ws.addEventListener('close', touch);
            ws.addEventListener('error', touch);
        } catch (e) {}
        return ws;
    }
    ChatQAWebSocket.prototype = OrigWS.prototype;
    ChatQAWebSocket.CONNECTING = 0;
    ChatQAWebSocket.OPEN = 1;
    ChatQAWebSocket.CLOSING = 2;
    ChatQAWebSocket.CLOSED = 3;
    try {
        Object.assign(ChatQAWebSocket, OrigWS);
    } catch (e) {}
    window.WebSocket = ChatQAWebSocket;
})();
"""



class PlaywrightAdapter(TargetAdapter):
    """
    Playwright Target Adapter ("The Hands").
    Performs purely mechanical web browser actions (clicks, keypresses, observation).
    Contains zero business reasoning or hardcoded conversation flows.
    """

    def __init__(
        self,
        input_selector: Optional[str] = None,
        send_btn_selector: Optional[str] = None,
        bot_message_selector: Optional[str] = None,
        chat_container_selector: Optional[str] = None,
        streaming_config: Optional[StreamingResponseConfig] = None,
        browser_mode: BrowserMode = BrowserMode.ISOLATED,
        cdp_url: Optional[str] = None,
    ):
        self.input_selector = input_selector
        self.send_btn_selector = send_btn_selector
        self.bot_message_selector = bot_message_selector
        self.chat_container_selector = chat_container_selector
        self.streaming_config = streaming_config or StreamingResponseConfig()
        self.browser_mode: BrowserMode = (
            browser_mode if isinstance(browser_mode, BrowserMode) else BrowserMode(str(browser_mode).upper())
        )
        self.cdp_url: Optional[str] = cdp_url

        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._chat_frame: Optional[Any] = None
        self._last_bot_message_count: int = 0
        self._last_observed_text: str = ""
        self._active_session: Optional[SessionContext] = None

        # Ownership & attachment tracking (Round 11)
        self._owns_browser: bool = True
        self._owns_context: bool = True
        self._owns_page: bool = True
        self._is_cdp_attached: bool = False
        self._instrumented_pages: Set[int] = set()
        self._instrumented_contexts: Set[int] = set()
        self._popup_switch_events: List[Dict[str, Any]] = []

        # Pause / Resume / Stop lifecycle primitives (Round 11)
        self._paused: bool = False
        self._stop_requested: bool = False
        self._preferred_url: Optional[str] = None

        # Diagnostics telemetry
        self._console_events: List[Dict[str, Any]] = []
        self._network_events: List[Dict[str, Any]] = []
        self._api_chat_submissions: List[Dict[str, Any]] = []
        self._evidence_dir: Optional[str] = None
        self._current_step: int = 0
        self.last_send_diagnostics: Optional[Dict[str, Any]] = None

        # Transport freshness & recovery telemetry
        self._active_websockets: List[Any] = []
        self._ws_error_frames: List[Dict[str, Any]] = []
        self._attempt_console_error_start_idx: int = 0
        self._last_transport_activity: float = time.time()
        self.stale_transport_threshold: float = 25.0
        self.NAVIGATION_NETWORKIDLE_TIMEOUT_MS: int = 15000
        self.NAVIGATION_UI_READY_TIMEOUT_MS: int = 10000
        self.last_navigation_telemetry: Dict[str, Any] = {}

    @property
    def page(self) -> Page:
        if not self._page:
            raise RuntimeError("Browser page has not been started. Call start() first.")
        return self._page

    @property
    def is_cdp_attached(self) -> bool:
        return bool(self._is_cdp_attached)

    @property
    def is_paused(self) -> bool:
        return bool(self._paused)

    @property
    def is_stop_requested(self) -> bool:
        return bool(self._stop_requested)

    def pause(self) -> None:
        """Pause sending new messages while preserving the active browser session."""
        self._paused = True

    def resume(self) -> None:
        """Resume execution with existing session state."""
        self._paused = False

    def request_stop(self) -> None:
        """Request graceful stop without closing externally attached Chrome resources."""
        self._stop_requested = True
        self._paused = False

    def _reset_transient_telemetry(self) -> None:
        """Reset transient per-execution telemetry without clearing browser auth or storage state."""
        self._console_events = []
        self._network_events = []
        self._api_chat_submissions = []
        self._active_websockets = []
        self._ws_error_frames = []
        self._attempt_console_error_start_idx = 0
        self._last_transport_activity = time.time()
        self.last_send_diagnostics = None
        self.last_navigation_telemetry = {}

    def _attach_diagnostics_listeners(self, reset_telemetry: bool = True) -> None:
        if not self._page:
            return
        if reset_telemetry:
            self._reset_transient_telemetry()
        page_id = id(self._page)
        if page_id in self._instrumented_pages:
            return

        def _on_console(msg):
            try:
                self._console_events.append({
                    "type": msg.type,
                    "text": msg.text,
                    "time": time.time(),
                })
            except Exception:
                pass

        def _on_request(req):
            try:
                self._last_transport_activity = time.time()
                is_chat = any(k in req.url.lower() for k in ("chat", "message", "api", "conversation"))
                event = {
                    "method": req.method,
                    "url": req.url,
                    "is_chat": is_chat,
                    "post_data": req.post_data[:500] if req.post_data else None,
                    "time": time.time(),
                }
                self._network_events.append(event)
                if is_chat and req.method == "POST":
                    self._api_chat_submissions.append(event)
            except Exception:
                pass

        def _on_response(resp):
            try:
                self._last_transport_activity = time.time()
                is_chat = any(k in resp.url.lower() for k in ("chat", "message", "api", "conversation"))
                body_sample = None
                if is_chat:
                    try:
                        t = resp.text()
                        body_sample = t[:500] if t else None
                    except Exception:
                        pass
                self._network_events.append({
                    "response_url": resp.url,
                    "status": resp.status,
                    "is_chat": is_chat,
                    "body_sample": body_sample,
                    "time": time.time(),
                })
            except Exception:
                pass

        def _on_requestfailed(req):
            try:
                self._last_transport_activity = time.time()
                self._network_events.append({
                    "failed_url": req.url,
                    "method": req.method,
                    "failure": str(req.failure),
                    "time": time.time(),
                })
            except Exception:
                pass

        def _on_ws(ws):
            try:
                self._active_websockets.append(ws)
                self._last_transport_activity = time.time()

                def _touch(*args, **kwargs):
                    self._last_transport_activity = time.time()

                def _on_frame_received(frame_data=None, *args, **kwargs):
                    self._last_transport_activity = time.time()
                    try:
                        payload = (
                            frame_data.get("payload")
                            if isinstance(frame_data, dict)
                            else getattr(frame_data, "payload", frame_data)
                        )
                        if isinstance(payload, bytes):
                            payload = payload.decode("utf-8", errors="ignore")
                        if isinstance(payload, str) and self._is_ws_error_frame_payload(payload):
                            self._ws_error_frames.append({
                                "payload": payload[:500],
                                "time": time.time(),
                            })
                    except Exception:
                        pass

                try:
                    ws.on("framereceived", _on_frame_received)
                    ws.on("framesent", _touch)
                    ws.on("close", _touch)
                except Exception:
                    pass
            except Exception:
                pass

        try:
            self._page.on("console", _on_console)
            self._page.on("request", _on_request)
            self._page.on("response", _on_response)
            self._page.on("requestfailed", _on_requestfailed)
            self._page.on("websocket", _on_ws)
            self._instrumented_pages.add(page_id)
        except Exception as exc:
            logger.warning("Failed to register diagnostics listeners on page: %s", exc)

    @staticmethod
    def _is_ws_error_frame_payload(raw: str) -> bool:
        s = (raw or "").strip()
        if not s:
            return False
        try:
            import json as _json
            obj = _json.loads(s)
            if isinstance(obj, dict):
                t = str(obj.get("type") or obj.get("event") or obj.get("kind") or "").lower()
                if t in ("error", "err", "fatal", "exception"):
                    return True
                err_val = obj.get("error")
                if err_val not in (None, False, ""):
                    return True
                st = obj.get("status") or obj.get("statusCode") or obj.get("code")
                if isinstance(st, int) and 400 <= st < 600:
                    return True
        except Exception:
            pass
        return False

    def drain_attempt_error_signals(self) -> List[str]:
        """
        Drain and return transport error sources observed since the start of the
        most recent send_message() call (e.g. 'ws_error_frame').
        """
        sources: List[str] = []
        ws_err = bool(getattr(self, "_ws_error_frames", None))
        if not ws_err and self._page is not None:
            try:
                in_page = self._page.evaluate(
                    "() => { const a = window.__chatqa_ws_error_frames || []; window.__chatqa_ws_error_frames = []; return a.length; }"
                )
                if in_page and int(in_page) > 0:
                    ws_err = True
            except Exception:
                pass
        else:
            if self._page is not None:
                try:
                    self._page.evaluate("() => { window.__chatqa_ws_error_frames = []; }")
                except Exception:
                    pass
        self._ws_error_frames = []
        if ws_err:
            sources.append("ws_error_frame")
        console_events = getattr(self, "_console_events", None) or []
        start_idx = int(getattr(self, "_attempt_console_error_start_idx", 0) or 0)
        new_console = console_events[start_idx:] if start_idx <= len(console_events) else console_events
        self._attempt_console_error_start_idx = len(console_events)
        if any(e.get("type") == "error" for e in new_console):
            sources.append("console_error")
        return sources

    @staticmethod
    def _is_non_usable_browser_url(url: Optional[str]) -> bool:
        """Return True if URL is empty, about:blank, or a browser-internal page."""
        u = (url or "").strip().lower()
        if not u or u == "about:blank":
            return True
        if u.startswith(("chrome://", "devtools://", "chrome-extension://", "edge://", "about:")):
            return True
        return False

    def _page_has_chat_signals(self, page_obj: Any) -> bool:
        """Heuristically check whether an existing page already displays chat UI elements."""
        try:
            if self.input_selector and page_obj.query_selector(self.input_selector):
                return True
            if self.chat_container_selector and page_obj.query_selector(self.chat_container_selector):
                return True
            if self.bot_message_selector and page_obj.query_selector(self.bot_message_selector):
                return True
            cand = page_obj.query_selector(
                "textarea, [role='textbox'], [contenteditable='true'], "
                "input[placeholder*='message' i], input[placeholder*='chat' i], "
                "input[placeholder*='ask' i], input[placeholder*='type' i], [role='log']"
            )
            if cand is not None:
                return True
        except Exception:
            pass
        return False

    def _select_attached_context_and_page(
        self,
        contexts: List[BrowserContext],
        preferred_url: Optional[str] = None,
    ) -> Tuple[BrowserContext, Page]:
        """
        Select an existing browser context and the most appropriate non-blank page
        for CDP attachment without creating new contexts or pages.
        """
        if not contexts:
            raise RuntimeError(
                "CDP attachment failed: No existing browser context found in the attached Chrome instance."
            )

        pref_host = ""
        pref_clean = (preferred_url or "").strip()
        if pref_clean:
            try:
                pref_host = (urlparse(pref_clean).hostname or "").lower()
            except Exception:
                pref_host = ""

        candidates: List[Tuple[int, BrowserContext, Page, str]] = []
        for ctx in contexts:
            pages = list(getattr(ctx, "pages", []) or [])
            for pg in pages:
                try:
                    if hasattr(pg, "is_closed") and callable(pg.is_closed) and pg.is_closed():
                        continue
                except Exception:
                    continue

                pg_url = ""
                try:
                    pg_url = str(getattr(pg, "url", "") or "")
                except Exception:
                    pg_url = ""

                if self._is_non_usable_browser_url(pg_url):
                    continue

                score = 10  # Base score for any non-blank application page
                if pref_clean and pg_url:
                    if pg_url.rstrip("/") == pref_clean.rstrip("/"):
                        score += 100
                    elif pref_host:
                        try:
                            pg_host = (urlparse(pg_url).hostname or "").lower()
                            if pg_host and pg_host == pref_host:
                                score += 30
                                pref_path = (urlparse(pref_clean).path or "").rstrip("/")
                                pg_path = (urlparse(pg_url).path or "").rstrip("/")
                                if pref_path and pg_path and (pg_path == pref_path or pg_path.startswith(pref_path + "/")):
                                    score += 20
                        except Exception:
                            pass

                if self._page_has_chat_signals(pg):
                    score += 50

                candidates.append((score, ctx, pg, pg_url))

        if not candidates:
            raise RuntimeError(
                "CDP attachment failed: No usable non-blank application page found in attached Chrome contexts. "
                "Open the target application/chatbot tab in Chrome before attaching."
            )

        # Sort descending by score
        candidates.sort(key=lambda c: c[0], reverse=True)
        top_score = candidates[0][0]
        top_candidates = [c for c in candidates if c[0] == top_score]

        if len(top_candidates) > 1:
            ambiguous_urls = [c[3] or "unknown" for c in top_candidates]
            raise RuntimeError(
                f"CDP attachment failed: Ambiguous matching tabs detected ({', '.join(ambiguous_urls)}) "
                "with equal priority. Specify preferred_url or close duplicate tabs."
            )

        return top_candidates[0][1], top_candidates[0][2]

    def _attach_context_page_listener(self, context: Optional[BrowserContext]) -> None:
        """
        Listen for newly opened tabs/popups on the active context and switch to
        relevant application/chatbot pages safely without closing previous pages.
        """
        if not context or not hasattr(context, "on"):
            return
        ctx_id = id(context)
        if ctx_id in self._instrumented_contexts:
            return

        def _on_new_page(new_page: Page) -> None:
            try:
                self._handle_new_context_page(new_page)
            except Exception as exc:
                logger.debug(f"Popup page handler ignored error: {exc}")

        try:
            context.on("page", _on_new_page)
            self._instrumented_contexts.add(ctx_id)
        except Exception as exc:
            logger.warning("Failed to register context page listener: %s", exc)

    def _handle_new_context_page(self, new_page: Page) -> bool:
        """
        Inspect a newly opened page/popup and switch active `_page` if it is a relevant
        application/chatbot page. Never closes the original page.
        Returns True if switched, False if ignored.
        """
        if new_page is None or new_page is self._page:
            return False
        try:
            if hasattr(new_page, "is_closed") and callable(new_page.is_closed) and new_page.is_closed():
                return False
        except Exception:
            return False

        # Give popup brief moment to commit URL if wait_for_load_state is supported
        try:
            cur_u = str(getattr(new_page, "url", "") or "")
            if (not cur_u or cur_u == "about:blank") and hasattr(new_page, "wait_for_load_state"):
                new_page.wait_for_load_state("domcontentloaded", timeout=1500)
        except Exception:
            pass

        new_url = ""
        try:
            new_url = str(getattr(new_page, "url", "") or "")
        except Exception:
            new_url = ""

        if self._is_non_usable_browser_url(new_url):
            return False

        # Check relevance: require chat selectors, chat signals, or configured preferred URL
        is_relevant = False
        if self._preferred_url and new_url:
            pref_clean = self._preferred_url.strip().lower()
            new_clean = new_url.strip().lower()
            if pref_clean and (pref_clean in new_clean or new_clean.startswith(pref_clean.rstrip("/"))):
                is_relevant = True

        if not is_relevant and self._page_has_chat_signals(new_page):
            is_relevant = True

        if not is_relevant:
            logger.debug(
                "Ignoring popup page %s: does not match preferred URL or contain chat signals/selectors.",
                new_url,
            )
            return False

        prev_url = ""
        try:
            prev_url = str(getattr(self._page, "url", "") or "") if self._page else ""
        except Exception:
            prev_url = ""

        # Switch active page without closing old page
        self._page = new_page
        self._owns_page = False if self._is_cdp_attached else self._owns_page
        self._chat_frame = None
        self._last_bot_message_count = 0
        self._last_observed_text = ""
        self._attach_diagnostics_listeners(reset_telemetry=False)
        self._popup_switch_events.append({
            "previous_url": prev_url,
            "new_url": new_url,
            "time": time.time(),
        })
        logger.info(f"Switched active page to newly opened tab/popup: {new_url}")
        return True

    def start(
        self,
        headless: bool = True,
        browser_mode: Optional[BrowserMode] = None,
        cdp_url: Optional[str] = None,
        preferred_url: Optional[str] = None,
    ) -> None:
        effective_mode_raw = browser_mode or self.browser_mode or BrowserMode.ISOLATED
        effective_mode = (
            effective_mode_raw
            if isinstance(effective_mode_raw, BrowserMode)
            else BrowserMode(str(effective_mode_raw).upper())
        )
        effective_cdp_url = cdp_url if cdp_url is not None else self.cdp_url

        if self._playwright is not None or self._browser is not None:
            self.stop()

        self.browser_mode = effective_mode
        self.cdp_url = effective_cdp_url
        self._paused = False
        self._stop_requested = False

        self._preferred_url = preferred_url

        if effective_mode == BrowserMode.CDP_ATTACHED:
            validated_cdp_url = validate_cdp_endpoint_url(effective_cdp_url)
            safe_cdp_url = sanitize_cdp_endpoint_url(validated_cdp_url)
            self._owns_browser = False
            self._owns_context = False
            self._owns_page = False

            pw = sync_playwright().start()
            self._playwright = pw
            try:
                self._browser = pw.chromium.connect_over_cdp(validated_cdp_url)
                contexts = list(getattr(self._browser, "contexts", []) or [])
                selected_ctx, selected_page = self._select_attached_context_and_page(
                    contexts=contexts,
                    preferred_url=preferred_url,
                )
                self._context = selected_ctx
                self._page = selected_page
                self._is_cdp_attached = True
                try:
                    self._page.evaluate(_WS_INIT_SCRIPT)
                except Exception:
                    pass
                self._attach_diagnostics_listeners(reset_telemetry=True)
                self._attach_context_page_listener(self._context)
                self._chat_frame = None
                self._last_bot_message_count = 0
                self._last_observed_text = ""
                self._active_session = None
                logger.info(f"Attached to external Chrome via CDP at {safe_cdp_url}")
            except Exception as exc:
                # Never fall back to launching an isolated browser; disconnect Playwright cleanly
                self._is_cdp_attached = False
                self._page = None
                self._context = None
                self._browser = None
                try:
                    pw.stop()
                except Exception:
                    pass
                self._playwright = None
                raw_exc_str = str(exc)
                safe_exc = raw_exc_str
                if validated_cdp_url and safe_cdp_url:
                    safe_exc = safe_exc.replace(validated_cdp_url, safe_cdp_url)
                if effective_cdp_url and safe_cdp_url:
                    safe_exc = safe_exc.replace(effective_cdp_url, safe_cdp_url)
                # Redact any other embedded URL credentials or devtools tokens in error message
                import re as _re
                safe_exc = _re.sub(
                    r'(?:ws|wss|http|https)://[^\s\'\"]+',
                    lambda m: sanitize_cdp_endpoint_url(m.group(0)),
                    safe_exc,
                )
                raise RuntimeError(
                    f"CDP browser attachment failed for endpoint '{safe_cdp_url}': {safe_exc}"
                ) from exc
            return

        # Default: BrowserMode.ISOLATED
        self._is_cdp_attached = False
        self._owns_browser = True
        self._owns_context = True
        self._owns_page = True

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=headless)
        self._context = self._browser.new_context()
        try:
            self._context.add_init_script(_WS_INIT_SCRIPT)
        except Exception:
            pass
        self._page = self._context.new_page()
        self._attach_diagnostics_listeners(reset_telemetry=True)
        self._attach_context_page_listener(self._context)
        self._chat_frame = None
        self._last_bot_message_count = 0
        self._last_observed_text = ""
        self._active_session = None

    def stop(self) -> None:
        # Close or detach any active session context first
        if self._active_session and self._active_session.is_active:
            try:
                self.close_context()
            except Exception:
                pass

        if self._is_cdp_attached:
            # Mandatory safety constraint: NEVER close externally owned page, context, or browser.
            self._page = None
            self._context = None
            self._browser = None
            self._chat_frame = None
            self._preferred_url = None
            if self._playwright:
                try:
                    self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None
            self._active_session = None
            return

        if self._page:
            if self._owns_page:
                try:
                    self._page.close()
                except Exception:
                    pass
            self._page = None
        if self._context:
            if self._owns_context:
                try:
                    self._context.close()
                except Exception:
                    pass
            self._context = None
        if self._browser:
            if self._owns_browser:
                try:
                    self._browser.close()
                except Exception:
                    pass
            self._browser = None
        if self._playwright:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
        self._active_session = None

    @property
    def active_session(self) -> Optional[SessionContext]:
        """Returns the currently active session context, if any."""
        return self._active_session

    def create_context(
        self,
        execution_id: str = "",
        scenario_id: str = "",
        config: Optional[SessionConfig] = None,
    ) -> SessionContext:
        """
        In BrowserMode.ISOLATED: create a new isolated BrowserContext for a single scenario execution,
        closing any previously active session context first to prevent leakage.
        In BrowserMode.CDP_ATTACHED: reuse the already attached external BrowserContext and Page
        without closing or creating any browser resources.
        """
        if not self._browser:
            raise RuntimeError("Browser not started. Call start() first.")

        cfg = config or SessionConfig(
            browser_mode=self.browser_mode,
            cdp_url=self.cdp_url if self.browser_mode == BrowserMode.CDP_ATTACHED else None,
        )

        if cfg.browser_mode == BrowserMode.CDP_ATTACHED or self.browser_mode == BrowserMode.CDP_ATTACHED:
            if not self._is_cdp_attached or self._context is None:
                raise RuntimeError(
                    "CDP attachment must be established via start() before calling create_context() in CDP_ATTACHED mode."
                )
            self._owns_browser = False
            self._owns_context = False
            self._owns_page = False

            if self._active_session and self._active_session.is_active:
                self._active_session.mark_closed(success=True, error=None)

            if self._page is None:
                contexts = list(getattr(self._browser, "contexts", []) or [])
                self._context, self._page = self._select_attached_context_and_page(contexts=contexts)

            self._attach_diagnostics_listeners(reset_telemetry=True)
            self._attach_context_page_listener(self._context)
            self._chat_frame = None
            self._last_bot_message_count = 0
            self._last_observed_text = ""

            session = SessionContext(
                execution_id=execution_id,
                scenario_id=scenario_id,
                auth_mode=cfg.auth_mode,
                browser_mode=BrowserMode.CDP_ATTACHED,
                credential_profile_name=cfg.credential_profile_name,
            )
            self._active_session = session
            return session

        # Close previous context if still active
        if self._active_session and self._active_session.is_active:
            self.close_context()

        # Close old page and context from start() if owned
        if self._page:
            if self._owns_page:
                try:
                    self._page.close()
                except Exception:
                    pass
            self._page = None
        if self._context:
            if self._owns_context:
                try:
                    self._context.close()
                except Exception:
                    pass
            self._context = None

        # Build context options for isolation
        context_options: Dict[str, Any] = {
            "viewport": {"width": cfg.viewport_width, "height": cfg.viewport_height},
            "ignore_https_errors": cfg.ignore_https_errors,
            "java_script_enabled": cfg.java_script_enabled,
        }
        if cfg.locale:
            context_options["locale"] = cfg.locale
        if cfg.timezone_id:
            context_options["timezone_id"] = cfg.timezone_id
        if cfg.extra_http_headers:
            context_options["extra_http_headers"] = cfg.extra_http_headers
        if cfg.user_agent:
            context_options["user_agent"] = cfg.user_agent

        # Create fresh isolated BrowserContext
        self._context = self._browser.new_context(**context_options)
        self._owns_context = True
        try:
            self._context.add_init_script(_WS_INIT_SCRIPT)
        except Exception:
            pass
        self._page = self._context.new_page()
        self._owns_page = True
        self._attach_diagnostics_listeners(reset_telemetry=True)
        self._attach_context_page_listener(self._context)
        self._chat_frame = None
        self._last_bot_message_count = 0
        self._last_observed_text = ""

        session = SessionContext(
            execution_id=execution_id,
            scenario_id=scenario_id,
            auth_mode=cfg.auth_mode,
            browser_mode=BrowserMode.ISOLATED,
            credential_profile_name=cfg.credential_profile_name,
        )
        self._active_session = session
        return session

    def close_context(self) -> SessionTeardownResult:
        """
        In BrowserMode.ISOLATED: close the active session's BrowserContext, ensuring all cookies,
        storage, and service workers are destroyed.
        In BrowserMode.CDP_ATTACHED: detach session metadata without closing externally owned
        page or context or clearing user authentication state.
        Failure-safe and idempotent.
        """
        start_ms = time.time() * 1000
        session = self._active_session
        if not session:
            return SessionTeardownResult(
                session_id="none",
                browser_context_id="none",
                success=True,
                cookies_cleared=not self._is_cdp_attached,
                storage_cleared=not self._is_cdp_attached,
                service_workers_cleared=not self._is_cdp_attached,
                external_browser_preserved=bool(self._is_cdp_attached),
                teardown_duration_ms=0.0,
            )

        if self._is_cdp_attached or not self._owns_context:
            # Never close externally owned page or context
            self._chat_frame = None
            self._last_bot_message_count = 0
            self._last_observed_text = ""
            session.mark_closed(success=True, error=None)
            self._active_session = None
            elapsed_ms = (time.time() * 1000) - start_ms
            return SessionTeardownResult(
                session_id=session.session_id,
                browser_context_id=session.browser_context_id,
                success=True,
                error=None,
                cookies_cleared=False,
                storage_cleared=False,
                service_workers_cleared=False,
                external_browser_preserved=True,
                teardown_duration_ms=round(elapsed_ms, 2),
            )

        error_msg: Optional[str] = None
        cookies_ok = True
        storage_ok = True
        sw_ok = True

        # 1. Close page if owned
        if self._page:
            if self._owns_page:
                try:
                    self._page.close()
                except Exception as e:
                    error_msg = f"Page close error: {e}"
            self._page = None

        # 2. Close browser context if owned (destroys cookies, localStorage, sessionStorage, SW)
        if self._context:
            if self._owns_context:
                try:
                    self._context.close()
                except Exception as e:
                    error_msg = f"Context close error: {e}"
                    cookies_ok = False
                    storage_ok = False
                    sw_ok = False
            self._context = None

        self._chat_frame = None
        self._last_bot_message_count = 0
        self._last_observed_text = ""

        success = error_msg is None
        session.mark_closed(success=success, error=error_msg)
        self._active_session = None

        elapsed_ms = (time.time() * 1000) - start_ms
        return SessionTeardownResult(
            session_id=session.session_id,
            browser_context_id=session.browser_context_id,
            success=success,
            error=error_msg,
            cookies_cleared=cookies_ok,
            storage_cleared=storage_ok,
            service_workers_cleared=sw_ok,
            external_browser_preserved=False,
            teardown_duration_ms=round(elapsed_ms, 2),
        )

    def navigate(self, url: str, wait_for_chat: bool = False) -> None:
        if not self._page:
            raise RuntimeError("Browser is not started. Call start() first.")
        self._chat_frame = None
        self._last_bot_message_count = 0
        self._last_observed_text = ""
        self._last_sent_user_message = ""
        is_local_scheme = url.startswith(("file:", "data:", "about:"))
        wait_cond = "load" if is_local_scheme else "networkidle"
        ni_timeout = int(getattr(self, "NAVIGATION_NETWORKIDLE_TIMEOUT_MS", 15000) or 15000)
        ui_ready_timeout = int(getattr(self, "NAVIGATION_UI_READY_TIMEOUT_MS", 10000) or 10000)
        ui_ready_sel = (
            self.input_selector
            or "textarea, input:not([type='hidden']), [role='textbox'], [contenteditable='true'], button, a[href], [role='log']"
        )

        if is_local_scheme:
            self._page.goto(url, wait_until=wait_cond, timeout=ni_timeout)
            self.last_navigation_telemetry = {
                "url": url,
                "strategy": wait_cond,
                "networkidle_timed_out": False,
                "ui_ready": True,
            }
        else:
            try:
                self._page.goto(url, wait_until="networkidle", timeout=ni_timeout)
                self.last_navigation_telemetry = {
                    "url": url,
                    "strategy": "networkidle",
                    "networkidle_timed_out": False,
                    "ui_ready": True,
                }
            except Exception as nav_exc:
                if "Timeout" not in type(nav_exc).__name__ and "timeout" not in str(nav_exc).lower():
                    raise
                self.last_navigation_telemetry = {
                    "url": url,
                    "strategy": "domcontentloaded_fallback",
                    "networkidle_timed_out": True,
                    "ui_ready": False,
                }
                self._page.goto(url, wait_until="domcontentloaded", timeout=ni_timeout)
                try:
                    self._page.wait_for_selector(ui_ready_sel, state="visible", timeout=ui_ready_timeout)
                    self.last_navigation_telemetry["ui_ready"] = True
                except Exception as ui_exc:
                    raise TimeoutError(
                        f"Navigation fallback to domcontentloaded succeeded for {url}, "
                        f"but UI readiness check timed out after {ui_ready_timeout}ms: {ui_exc}"
                    ) from ui_exc

        if wait_for_chat:
            target_sel = self.input_selector or "textarea, input:not([type='hidden']), [role='textbox']"
            self._page.wait_for_selector(target_sel, state="visible", timeout=ui_ready_timeout)
            if self.bot_message_selector:
                bot_elements = self._page.query_selector_all(self.bot_message_selector)
                self._last_bot_message_count = len(bot_elements)
                if bot_elements:
                    self._last_observed_text = bot_elements[-1].inner_text().strip()

    def probe_in_disposable_context(
        self,
        url: str,
        prior_user_messages: List[str],
        failing_message: str,
        config: Optional[SessionConfig] = None,
        screenshot_path: Optional[str] = None,
        observe_timeout_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        """
        Execute a reproducibility probe inside an isolated, disposable BrowserContext
        WITHOUT closing, replacing, or mutating the primary active session context.

        Replays `prior_user_messages` (up to step - 1) so multi-turn conversational state
        reaches the exact stage under test before sending `failing_message`, then tears down
        the disposable probe context in `finally` and restores all primary-session handles.
        """
        if not self._browser:
            raise RuntimeError("Browser not started. Call start() first.")

        if self._is_cdp_attached or (config and getattr(config, "browser_mode", None) == BrowserMode.CDP_ATTACHED):
            logger.info("ATTACHED_SESSION_PROBE_SKIPPED: Disposable context probe is disabled in CDP_ATTACHED mode.")
            return {
                "reply": "",
                "screenshot_path": None,
                "error": "ATTACHED_SESSION_PROBE_SKIPPED",
                "skipped": True,
            }

        # Snapshot primary session state so it remains 100% untouched after probe
        saved_context = self._context
        saved_page = self._page
        saved_chat_frame = self._chat_frame
        saved_bot_count = self._last_bot_message_count
        saved_observed_text = self._last_observed_text
        saved_last_sent = self._last_sent_user_message
        saved_active_session = self._active_session
        saved_console = list(self._console_events)
        saved_network = list(self._network_events)
        saved_api = list(self._api_chat_submissions)
        saved_ws = list(self._active_websockets)
        saved_ws_err = list(self._ws_error_frames)
        saved_last_transport = self._last_transport_activity
        saved_evidence_dir = self._evidence_dir

        cfg = config or SessionConfig()
        context_options: Dict[str, Any] = {
            "viewport": {"width": cfg.viewport_width, "height": cfg.viewport_height},
            "ignore_https_errors": cfg.ignore_https_errors,
            "java_script_enabled": cfg.java_script_enabled,
        }
        if cfg.locale:
            context_options["locale"] = cfg.locale
        if cfg.timezone_id:
            context_options["timezone_id"] = cfg.timezone_id
        if cfg.extra_http_headers:
            context_options["extra_http_headers"] = cfg.extra_http_headers
        if cfg.user_agent:
            context_options["user_agent"] = cfg.user_agent

        probe_ctx: Optional[BrowserContext] = None
        probe_page: Optional[Page] = None
        captured_shot: Optional[str] = None
        try:
            probe_ctx = self._browser.new_context(**context_options)
            try:
                probe_ctx.add_init_script(_WS_INIT_SCRIPT)
            except Exception:
                pass
            probe_page = probe_ctx.new_page()

            self._context = probe_ctx
            self._page = probe_page
            self._evidence_dir = None  # Avoid overwriting main-session step diagnostics
            self._attach_diagnostics_listeners()
            self._chat_frame = None
            self._last_bot_message_count = 0
            self._last_observed_text = ""

            self.navigate(url, wait_for_chat=False)
            time.sleep(0.5)

            for prior_msg in prior_user_messages:
                self.send_message(prior_msg)
                self.observe_response(timeout_seconds=observe_timeout_seconds)

            self.send_message(failing_message)
            probe_obs = self.observe_response(timeout_seconds=observe_timeout_seconds)
            probe_reply = probe_obs.text or ""

            if screenshot_path:
                try:
                    probe_page.screenshot(path=screenshot_path)
                    captured_shot = screenshot_path
                except Exception:
                    pass

            return {
                "reply": probe_reply,
                "screenshot_path": captured_shot,
                "error": None,
            }
        except Exception as probe_err:
            return {
                "reply": "",
                "screenshot_path": captured_shot,
                "error": str(probe_err),
            }
        finally:
            if probe_page is not None:
                try:
                    probe_page.close()
                except Exception:
                    pass
            if probe_ctx is not None:
                try:
                    probe_ctx.close()
                except Exception:
                    pass
            self._context = saved_context
            self._page = saved_page
            self._chat_frame = saved_chat_frame
            self._last_bot_message_count = saved_bot_count
            self._last_observed_text = saved_observed_text
            self._last_sent_user_message = saved_last_sent
            self._active_session = saved_active_session
            self._console_events = saved_console
            self._network_events = saved_network
            self._api_chat_submissions = saved_api
            self._active_websockets = saved_ws
            self._ws_error_frames = saved_ws_err
            self._last_transport_activity = saved_last_transport
            self._evidence_dir = saved_evidence_dir

    def set_chat_selectors(
        self,
        input_selector: str,
        send_btn_selector: str,
        bot_message_selector: Optional[str] = None,
        chat_container_selector: Optional[str] = None,
        frame_url: Optional[str] = None,
        frame_name: Optional[str] = None,
    ) -> None:
        """
        Dynamically adopts discovered selectors from the ChatbotReadinessDetector
        without relying on static site-specific defaults, with full frame awareness.
        """
        self.input_selector = input_selector
        self.send_btn_selector = send_btn_selector
        if bot_message_selector:
            self.bot_message_selector = bot_message_selector
        if chat_container_selector:
            self.chat_container_selector = chat_container_selector

        # Resolve frame if chat resides inside an iframe
        self._chat_frame = None
        if self._page and (frame_url or frame_name):
            for frame in self._page.frames:
                if frame == self._page.main_frame:
                    continue
                if (frame_url and frame.url == frame_url) or (frame_name and frame.name == frame_name):
                    self._chat_frame = frame
                    break

        # Update initial message count
        target = self._chat_frame or self._page
        if target and self.bot_message_selector:
            try:
                bot_elements = target.query_selector_all(self.bot_message_selector)
                self._last_bot_message_count = len(bot_elements)
                if bot_elements:
                    self._last_observed_text = bot_elements[-1].inner_text().strip()
            except Exception:
                pass

    def wait_for_condition(
        self, predicate, timeout_ms: int = 5000, poll_interval_ms: int = 100
    ) -> bool:
        """
        Semantic waiting for a state transition predicate instead of blind sleep.
        """
        start = time.time()
        max_sec = timeout_ms / 1000.0
        interval_sec = poll_interval_ms / 1000.0
        while time.time() - start < max_sec:
            try:
                if predicate():
                    return True
            except Exception:
                pass
            time.sleep(interval_sec)
        return False

    def _get_frame_depth(self, frame: Any) -> int:
        """
        Safely computes the nesting depth of a frame relative to page.main_frame.
        Top-level frame is depth 0.
        """
        if not self._page or frame == self._page or frame == getattr(self._page, "main_frame", None):
            return 0
        depth = 0
        curr = frame
        visited = set()
        while curr and curr != self._page.main_frame and curr not in visited:
            visited.add(curr)
            depth += 1
            try:
                curr = getattr(curr, "parent_frame", None)
            except Exception:
                break
        return depth

    def _find_frame_for_candidate(self, cand: UIElementCandidate) -> Any:
        """
        Locates the active Playwright Frame for a candidate across nested frames,
        handling detached and reloaded frames gracefully.
        """
        if not self._page:
            return None
        if not cand.is_in_frame:
            return self._page

        valid_frames = []
        for f in getattr(self._page, "frames", []):
            if f == getattr(self._page, "main_frame", None):
                continue
            try:
                if getattr(f, "is_detached", lambda: False)():
                    continue
                valid_frames.append(f)
            except Exception:
                continue

        # 1. Exact match by both frame_url and frame_name
        for f in valid_frames:
            try:
                if (cand.frame_url and f.url == cand.frame_url) and (cand.frame_name and f.name == cand.frame_name):
                    return f
            except Exception:
                pass

        # 2. Match by frame_name or url
        for f in valid_frames:
            try:
                if cand.frame_name and f.name == cand.frame_name:
                    return f
                if cand.frame_url and (f.url == cand.frame_url or cand.frame_url in f.url or f.url in cand.frame_url):
                    return f
            except Exception:
                pass

        # 3. Match by frame_depth
        if cand.frame_depth > 0:
            for f in valid_frames:
                try:
                    if self._get_frame_depth(f) == cand.frame_depth:
                        return f
                except Exception:
                    pass

        if valid_frames:
            return valid_frames[0]
        return self._page

    def resolve_target(
        self, hint: Optional[str], page_state: Optional[PageState] = None
    ) -> TargetResolutionResult:
        """
        Universally resolves a target across top-level document, nested frames,
        and open Shadow DOM using a strict 5-tier resolution priority.
        """
        if not hint or not str(hint).strip():
            return TargetResolutionResult(
                context=self._page,
                locator=None,
                locator_strategy="none",
                tier=ResolutionTier.UNRESOLVED,
                confidence=0.0,
                is_in_frame=False,
                frame_depth=0,
                is_in_shadow=False,
                shadow_depth=0,
                resolution_reason="No hint provided",
                coordinates=None,
                is_resolved=False,
            )

        clean_hint = str(hint).strip().strip("[]'\"")
        if clean_hint.lower().startswith("id="):
            clean_hint = clean_hint[3:].strip().strip("[]'\"")
        elif clean_hint.lower().startswith("target="):
            clean_hint = clean_hint[7:].strip().strip("[]'\"")

        target_elem: Optional[UIElementCandidate] = None
        if page_state and page_state.interactive_elements:
            h = clean_hint.lower()
            # 1. Direct ID match
            for elem in page_state.interactive_elements:
                if elem.id == clean_hint or elem.id.lower() == h:
                    target_elem = elem
                    break
            # 2. Selector hint match
            if not target_elem:
                for elem in page_state.interactive_elements:
                    if elem.selector_hint == clean_hint:
                        target_elem = elem
                        break
            # 3. Accessible name match
            if not target_elem:
                for elem in page_state.interactive_elements:
                    cand_name = (elem.accessible_name or "").lower()
                    if cand_name and (h == cand_name or h in cand_name or cand_name in h):
                        target_elem = elem
                        break
            # 4. Visible text match
            if not target_elem:
                for elem in page_state.interactive_elements:
                    cand_text = (elem.text or "").lower()
                    if cand_text and (h == cand_text or h in cand_text or cand_text in h):
                        target_elem = elem
                        break

        # If a candidate was found in page_state
        if target_elem:
            context = self._find_frame_for_candidate(target_elem)
            frame_depth = target_elem.frame_depth
            if context and hasattr(self, "_get_frame_depth") and context != self._page:
                try:
                    frame_depth = self._get_frame_depth(context) or target_elem.frame_depth
                except Exception:
                    pass

            is_in_frame = target_elem.is_in_frame or (context != self._page and context is not None)

            # Tier 1: Role + Accessible Name (Semantic)
            if target_elem.role and target_elem.accessible_name:
                role_val = target_elem.role.lower().strip()
                tag_to_aria = {
                    "a": "link",
                    "textarea": "textbox",
                    "select": "combobox",
                    "img": "img",
                }
                aria_role = tag_to_aria.get(role_val, role_val)
                escaped_name = target_elem.accessible_name.replace("'", "\\'")
                locator = f"role={aria_role}[name='{escaped_name}']"
                return TargetResolutionResult(
                    context=context,
                    locator=locator,
                    locator_strategy="accessible_semantic",
                    tier=ResolutionTier.TIER_1_ACCESSIBLE_SEMANTIC,
                    confidence=0.95,
                    is_in_frame=is_in_frame,
                    frame_depth=frame_depth,
                    is_in_shadow=target_elem.is_in_shadow,
                    shadow_depth=target_elem.shadow_depth,
                    resolution_reason=f"Resolved via semantic role '{aria_role}' and accessible name '{target_elem.accessible_name}'",
                    coordinates=None,
                    is_resolved=True,
                )

            # Tier 2: Accessibility Attributes (placeholder, aria-label, title)
            if target_elem.placeholder:
                escaped_ph = target_elem.placeholder.replace("'", "\\'")
                return TargetResolutionResult(
                    context=context,
                    locator=f"[placeholder='{escaped_ph}']",
                    locator_strategy="placeholder",
                    tier=ResolutionTier.TIER_2_ACCESSIBILITY_ATTRIBUTES,
                    confidence=0.85,
                    is_in_frame=is_in_frame,
                    frame_depth=frame_depth,
                    is_in_shadow=target_elem.is_in_shadow,
                    shadow_depth=target_elem.shadow_depth,
                    resolution_reason=f"Resolved via placeholder '{target_elem.placeholder}'",
                    coordinates=None,
                    is_resolved=True,
                )
            if target_elem.accessible_name:
                escaped_name = target_elem.accessible_name.replace("'", "\\'")
                return TargetResolutionResult(
                    context=context,
                    locator=f"[aria-label='{escaped_name}']",
                    locator_strategy="aria_label",
                    tier=ResolutionTier.TIER_2_ACCESSIBILITY_ATTRIBUTES,
                    confidence=0.85,
                    is_in_frame=is_in_frame,
                    frame_depth=frame_depth,
                    is_in_shadow=target_elem.is_in_shadow,
                    shadow_depth=target_elem.shadow_depth,
                    resolution_reason=f"Resolved via accessible name/aria-label '{target_elem.accessible_name}'",
                    coordinates=None,
                    is_resolved=True,
                )

            # Tier 3: Visible Text / :has-text()
            if target_elem.text:
                escaped_text = target_elem.text.replace("'", "\\'")
                return TargetResolutionResult(
                    context=context,
                    locator=f":has-text('{escaped_text}')",
                    locator_strategy="visible_text",
                    tier=ResolutionTier.TIER_3_VISIBLE_TEXT,
                    confidence=0.75,
                    is_in_frame=is_in_frame,
                    frame_depth=frame_depth,
                    is_in_shadow=target_elem.is_in_shadow,
                    shadow_depth=target_elem.shadow_depth,
                    resolution_reason=f"Resolved via visible text '{target_elem.text}'",
                    coordinates=None,
                    is_resolved=True,
                )

            # Tier 4: Stable DOM Attributes (id, data-chatqa-id, selector_hint)
            if target_elem.selector_hint:
                return TargetResolutionResult(
                    context=context,
                    locator=target_elem.selector_hint,
                    locator_strategy="stable_attribute",
                    tier=ResolutionTier.TIER_4_STABLE_ATTRIBUTES,
                    confidence=0.70,
                    is_in_frame=is_in_frame,
                    frame_depth=frame_depth,
                    is_in_shadow=target_elem.is_in_shadow,
                    shadow_depth=target_elem.shadow_depth,
                    resolution_reason=f"Resolved via stable selector attribute '{target_elem.selector_hint}'",
                    coordinates=None,
                    is_resolved=True,
                )

            # Tier 5: Bounding Box Geometry Fallback
            # Reject if candidate is not visible or has invalid bounding box
            if (
                target_elem.is_visible
                and target_elem.bounding_box
                and target_elem.bounding_box.get("width", 0) > 0
                and target_elem.bounding_box.get("height", 0) > 0
            ):
                bx = target_elem.bounding_box["x"]
                by = target_elem.bounding_box["y"]
                bw = target_elem.bounding_box["width"]
                bh = target_elem.bounding_box["height"]
                coords = {"x": bx + bw / 2.0, "y": by + bh / 2.0}
                return TargetResolutionResult(
                    context=context,
                    locator=None,
                    locator_strategy="geometry_fallback",
                    tier=ResolutionTier.TIER_5_GEOMETRY_FALLBACK,
                    confidence=0.50,
                    is_in_frame=is_in_frame,
                    frame_depth=frame_depth,
                    is_in_shadow=target_elem.is_in_shadow,
                    shadow_depth=target_elem.shadow_depth,
                    resolution_reason="Resolved via bounding box center geometry",
                    coordinates=coords,
                    is_resolved=True,
                )

            # Rejection of geometry fallback or invalid candidate
            return TargetResolutionResult(
                context=context,
                locator=None,
                locator_strategy="unresolved",
                tier=ResolutionTier.UNRESOLVED,
                confidence=0.0,
                is_in_frame=is_in_frame,
                frame_depth=frame_depth,
                is_in_shadow=target_elem.is_in_shadow,
                shadow_depth=target_elem.shadow_depth,
                resolution_reason="Candidate not visible or lacks valid geometry",
                coordinates=None,
                is_resolved=False,
            )

        # Candidate was NOT in page_state. Check raw hint across frames
        frames_to_search = []
        if self._page:
            frames_to_search.append(self._page)
            for f in getattr(self._page, "frames", []):
                if f != getattr(self._page, "main_frame", None):
                    try:
                        if not getattr(f, "is_detached", lambda: False)():
                            frames_to_search.append(f)
                    except Exception:
                        pass
        else:
            frames_to_search = [None]

        # Check if clean_hint is a CSS selector (Tier 4)
        if clean_hint.startswith(("#", ".", "[", "button", "input", "textarea", "a[")):
            for ctx in frames_to_search:
                if ctx and hasattr(ctx, "query_selector"):
                    try:
                        if ctx.query_selector(clean_hint):
                            is_in_frame = ctx != self._page
                            frame_depth = self._get_frame_depth(ctx) if is_in_frame else 0
                            return TargetResolutionResult(
                                context=ctx,
                                locator=clean_hint,
                                locator_strategy="stable_attribute",
                                tier=ResolutionTier.TIER_4_STABLE_ATTRIBUTES,
                                confidence=0.70,
                                is_in_frame=is_in_frame,
                                frame_depth=frame_depth,
                                is_in_shadow=False,
                                shadow_depth=0,
                                resolution_reason="Resolved selector across frames",
                                coordinates=None,
                                is_resolved=True,
                            )
                    except Exception:
                        pass
            return TargetResolutionResult(
                context=self._page,
                locator=clean_hint,
                locator_strategy="stable_attribute",
                tier=ResolutionTier.TIER_4_STABLE_ATTRIBUTES,
                confidence=0.70,
                is_in_frame=False,
                frame_depth=0,
                is_in_shadow=False,
                shadow_depth=0,
                resolution_reason="Resolved selector hint directly",
                coordinates=None,
                is_resolved=True,
            )

        # Check visible text (Tier 3) across frames
        escaped_hint = clean_hint.replace("'", "\\'")
        text_loc = f":has-text('{escaped_hint}')"
        for ctx in frames_to_search:
            if ctx and hasattr(ctx, "locator"):
                try:
                    loc = ctx.locator(text_loc)
                    if loc.count() > 0:
                        is_in_frame = ctx != self._page
                        frame_depth = self._get_frame_depth(ctx) if is_in_frame else 0
                        return TargetResolutionResult(
                            context=ctx,
                            locator=text_loc,
                            locator_strategy="visible_text",
                            tier=ResolutionTier.TIER_3_VISIBLE_TEXT,
                            confidence=0.75,
                            is_in_frame=is_in_frame,
                            frame_depth=frame_depth,
                            is_in_shadow=False,
                            shadow_depth=0,
                            resolution_reason=f"Found visible text '{clean_hint}' across frames",
                            coordinates=None,
                            is_resolved=True,
                        )
                except Exception:
                    pass

        # Target could not be resolved
        return TargetResolutionResult(
            context=self._page,
            locator=None,
            locator_strategy="unresolved",
            tier=ResolutionTier.UNRESOLVED,
            confidence=0.0,
            is_in_frame=False,
            frame_depth=0,
            is_in_shadow=False,
            shadow_depth=0,
            resolution_reason=f"Could not resolve hint '{clean_hint}' in any frame or candidate",
            coordinates=None,
            is_resolved=False,
        )

    def _resolve_target_context(self, elem: Optional[Any]) -> Any:
        """
        Delegates target context resolution to resolve_target and frame finder.
        """
        if not self._page:
            raise RuntimeError("Browser is not started.")
        if elem is None:
            return self._page
        if isinstance(elem, UIElementCandidate):
            return self._find_frame_for_candidate(elem)
        if isinstance(elem, str):
            res = self.resolve_target(elem)
            return res.context or self._page
        if getattr(elem, "is_in_frame", False):
            for frame in getattr(self._page, "frames", []):
                if frame == getattr(self._page, "main_frame", None):
                    continue
                try:
                    if getattr(frame, "is_detached", lambda: False)():
                        continue
                    frame_url = getattr(elem, "frame_url", None)
                    frame_name = getattr(elem, "frame_name", None)
                    if (frame_url and frame.url == frame_url) or (frame_name and frame.name == frame_name):
                        return frame
                except Exception:
                    continue
        return self._page

    def execute_navigation_action(self, action: NavigationAction, page_state: PageState) -> bool:
        """
        Executes a high-level action decided by the NavigationAgent.
        Resolves candidate IDs dynamically across frames against the current page.
        """
        if not self._page:
            raise RuntimeError("Browser is not started.")

        try:
            # 1. Resolve Target Candidate and Context using resolve_target
            target_res = self.resolve_target(action.target_candidate_id, page_state)
            context = target_res.context or self._page
            target_selector = target_res.locator

            # 2. Execute by Action Type
            if action.action_type in [NavigationActionType.CLICK, NavigationActionType.DISMISS_OVERLAY]:
                if target_selector:
                    context.wait_for_selector(target_selector, state="visible", timeout=5000)
                    context.click(target_selector)
                    self._page.wait_for_timeout(400)
                    return True
                elif target_res.tier == ResolutionTier.TIER_5_GEOMETRY_FALLBACK and target_res.coordinates:
                    coords = target_res.coordinates
                    if hasattr(context, "mouse"):
                        context.mouse.click(coords["x"], coords["y"])
                    elif hasattr(self._page, "mouse"):
                        self._page.mouse.click(coords["x"], coords["y"])
                    self._page.wait_for_timeout(400)
                    return True
                return False

            elif action.action_type == NavigationActionType.TYPE:
                if not target_selector or action.input_value is None:
                    return False
                context.wait_for_selector(target_selector, state="visible", timeout=5000)
                context.fill(target_selector, action.input_value)
                self._page.wait_for_timeout(200)
                return True

            elif action.action_type == NavigationActionType.NAVIGATE:
                if not action.input_value:
                    return False
                self._page.goto(action.input_value, wait_until="networkidle", timeout=15000)
                return True

            elif action.action_type == NavigationActionType.WAIT:
                self._page.wait_for_timeout(1000)
                return True

            elif action.action_type == NavigationActionType.SCROLL:
                self._page.evaluate("window.scrollBy(0, 300)")
                self._page.wait_for_timeout(300)
                return True

            elif action.action_type == NavigationActionType.FINISH:
                return True

            return False
        except Exception:
            return False

    def _find_chat_input_candidate(self, page_state: PageState) -> Optional[UIElementCandidate]:
        """
        Universally discovers the best chatbot input candidate from PageObserver candidates
        without domain-specific or vendor-specific selectors.
        """
        if not page_state or not page_state.interactive_elements:
            return None

        candidates = [
            c for c in page_state.interactive_elements
            if c.is_visible and c.is_enabled
        ]

        excluded_types = {"password", "hidden", "checkbox", "radio", "submit", "file", "button", "reset", "image"}
        text_candidates = [
            c for c in candidates
            if c.input_type not in excluded_types
            and (c.tag_name in ("input", "textarea") or c.role in ("textbox", "input", "textarea"))
        ]

        if not text_candidates:
            return None

        chat_keywords = ("message", "ask", "chat", "type", "write", "say", "talk", "prompt", "question", "help", "query")

        def score_candidate(c: UIElementCandidate) -> float:
            score = 0.0
            if c.tag_name == "textarea" or c.role == "textarea":
                score += 10.0
            elif c.role == "textbox":
                score += 5.0
            elif c.tag_name == "input":
                score += 3.0

            text_corpus = f"{c.accessible_name or ''} {c.placeholder or ''} {c.selector_hint or ''} {c.id or ''}".lower()
            for kw in chat_keywords:
                if kw in text_corpus:
                    score += 15.0

            if c.viewport_relative and c.viewport_relative.get("y_pct", 0.0) > 0.4:
                score += 5.0

            return score

        text_candidates.sort(key=score_candidate, reverse=True)
        return text_candidates[0]

    def _discover_input_in_dom(self, context: Any) -> Optional[Any]:
        """
        Scans a page or frame DOM for any standard visible, enabled text input or textarea.
        """
        generic_selectors = [
            'textarea:not([disabled])',
            '[contenteditable="true"]',
            '[role="textbox"]:not([disabled])',
            'input[type="text"]:not([disabled])',
            'input:not([type]):not([disabled])',
        ]
        for sel in generic_selectors:
            try:
                loc = context.locator(sel)
                cnt = loc.count()
                if cnt > 0:
                    for i in range(cnt):
                        el = loc.nth(i)
                        if el.is_visible():
                            return el
            except Exception:
                continue
        return None

    def _find_send_button_locator(self, context: Any, page_state: Optional[PageState] = None) -> Optional[Any]:
        """
        Discovers a send/submit button locator associated with the chat input.
        """
        # 1. If configured send_btn_selector exists on context
        if self.send_btn_selector:
            try:
                loc = context.locator(self.send_btn_selector)
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                pass

        # 2. PageState button candidates with send signals
        if page_state and page_state.interactive_elements:
            for c in page_state.interactive_elements:
                if not (c.is_visible and c.is_enabled):
                    continue
                if c.role in ("button", "input") or c.tag_name == "button":
                    txt = f"{c.accessible_name or ''} {c.text or ''} {c.selector_hint or ''}".lower()
                    if any(s in txt for s in ("send", "submit", "arrow")):
                        res = self.resolve_target(c.id, page_state)
                        if res.is_resolved and res.locator:
                            btn_ctx = res.context or context
                            try:
                                loc = btn_ctx.locator(res.locator)
                                if loc.count() > 0 and loc.first.is_visible():
                                    return loc.first
                            except Exception:
                                pass

        # 3. Generic DOM selectors for submit / send buttons
        generic_btn_selectors = [
            'form button[type="submit"]:visible',
            'button[type="submit"]:visible',
            'input[type="submit"]:visible',
            'button[aria-label*="send" i]:visible',
            '[role="button"][aria-label*="send" i]:visible',
            'button[id*="send" i]:visible',
            'button[id*="submit" i]:visible',
            'button:has-text("Send"):visible',
            'button:has-text("Submit"):visible',
            'form button:has(svg):visible',
            'button:has(svg):visible',
        ]
        for sel in generic_btn_selectors:
            try:
                loc = context.locator(sel)
                if loc.count() > 0:
                    return loc.first
            except Exception:
                continue

        return None

    def _get_effective_target(self) -> Any:
        if not self._page:
            raise RuntimeError("Browser is not started.")
        if self._chat_frame:
            try:
                if not getattr(self._chat_frame, "is_detached", lambda: False)():
                    return self._chat_frame
            except Exception:
                self._chat_frame = None

        # Check if main page has input element (configured or discovered)
        try:
            if self.input_selector and self._page.query_selector(self.input_selector):
                return self._page
            if self._discover_input_in_dom(self._page):
                return self._page
        except Exception:
            pass

        # Check child/nested frames dynamically
        for frame in getattr(self._page, "frames", []):
            if frame == getattr(self._page, "main_frame", None):
                continue
            try:
                if getattr(frame, "is_detached", lambda: False)():
                    continue
                if self.input_selector and frame.query_selector(self.input_selector):
                    self._chat_frame = frame
                    return frame
                if self._discover_input_in_dom(frame):
                    self._chat_frame = frame
                    return frame
            except Exception:
                continue

        # Check child frames for send button or bot message
        for frame in getattr(self._page, "frames", []):
            if frame == getattr(self._page, "main_frame", None):
                continue
            try:
                if getattr(frame, "is_detached", lambda: False)():
                    continue
                if self.send_btn_selector and frame.query_selector(self.send_btn_selector):
                    self._chat_frame = frame
                    return frame
                if self.bot_message_selector and frame.query_selector(self.bot_message_selector):
                    self._chat_frame = frame
                    return frame
            except Exception:
                continue

        return self._page

    def check_transport_freshness(self, target_context: Any = None) -> Dict[str, Any]:
        """
        Evaluates the health and freshness of the underlying transport connection (WebSocket/HTTP)
        before executing a chat message transmission.
        Returns a structured dictionary describing health, idle time, and WebSocket status.
        """
        if not self._page:
            return {
                "healthy": False,
                "reason": "browser_not_started",
                "idle_seconds": 0.0,
                "stale_threshold": self.stale_transport_threshold,
                "is_stale": False,
                "has_websockets": False,
                "ws_disconnected": False,
                "playwright_ws": {"total": 0, "open": 0, "closed": 0},
                "in_page_ws": {"tracked_count": 0, "open_count": 0, "closed_count": 0},
            }

        now = time.time()
        idle_seconds = max(0.0, now - self._last_transport_activity)
        is_stale = idle_seconds > self.stale_transport_threshold

        ctx = target_context or self._page
        in_page_ws_status: Dict[str, Any] = {"tracked_count": 0, "open_count": 0, "closed_count": 0}
        if ctx and hasattr(ctx, "evaluate"):
            try:
                eval_res = ctx.evaluate("""() => {
                    const wsList = window.__chatqa_tracked_ws || [];
                    if (!wsList.length) return { tracked_count: 0, open_count: 0, closed_count: 0 };
                    let openCount = 0;
                    let closedCount = 0;
                    let connectingCount = 0;
                    for (const ws of wsList) {
                        try {
                            if (ws.readyState === 1) openCount++;
                            else if (ws.readyState === 3) closedCount++;
                            else if (ws.readyState === 0) connectingCount++;
                        } catch (e) {}
                    }
                    return {
                        tracked_count: wsList.length,
                        open_count: openCount,
                        closed_count: closedCount,
                        connecting_count: connectingCount,
                        last_ready_state: wsList.length > 0 ? wsList[wsList.length - 1].readyState : -1
                    };
                }""")
                if isinstance(eval_res, dict):
                    in_page_ws_status = eval_res
            except Exception:
                pass

        # Check Playwright-tracked WebSockets
        pw_ws_count = len(self._active_websockets)
        pw_closed_count = 0
        pw_open_count = 0
        for ws in self._active_websockets:
            try:
                if hasattr(ws, "is_closed") and ws.is_closed():
                    pw_closed_count += 1
                else:
                    pw_open_count += 1
            except Exception:
                pass

        has_websockets = (pw_ws_count > 0) or (in_page_ws_status.get("tracked_count", 0) > 0)

        # Determine if WebSocket is disconnected
        ws_disconnected = False
        if has_websockets:
            if in_page_ws_status.get("tracked_count", 0) > 0 and in_page_ws_status.get("open_count", 0) == 0:
                ws_disconnected = True
            elif pw_ws_count > 0 and pw_open_count == 0 and pw_closed_count > 0:
                ws_disconnected = True
            elif pw_ws_count > 0 and hasattr(self._active_websockets[-1], "is_closed") and self._active_websockets[-1].is_closed():
                ws_disconnected = True

        # Freshness decision:
        # Healthy if:
        # 1. Not stale (idle_seconds <= stale_transport_threshold)
        # 2. WebSocket is not disconnected (if websockets are in use)
        is_healthy = (not is_stale) and (not ws_disconnected)

        reason = "healthy"
        if ws_disconnected:
            reason = "websocket_disconnected"
        elif is_stale:
            reason = "stale_idle"

        return {
            "healthy": is_healthy,
            "reason": reason,
            "idle_seconds": round(idle_seconds, 2),
            "stale_threshold": self.stale_transport_threshold,
            "is_stale": is_stale,
            "has_websockets": has_websockets,
            "ws_disconnected": ws_disconnected,
            "playwright_ws": {
                "total": pw_ws_count,
                "open": pw_open_count,
                "closed": pw_closed_count,
            },
            "in_page_ws": in_page_ws_status,
        }

    def recover_transport(
        self,
        target_context: Any = None,
        input_locator: Any = None,
    ) -> Dict[str, Any]:
        """
        Generic, multi-stage recovery pipeline to restore a stale or dropped chat transport
        without altering session context or fabricating PASS.

        Stage 1: Soft Awaken & Reactivation (dispatch focus, online, visibilitychange; focus/click input locator).
        Stage 2: Generic DOM Reconnect/Retry Element (search for visible retry/reconnect buttons).
        Stage 3: Safe Abort if all non-destructive recovery stages fail.
        """
        if not self._page:
            return {"success": False, "stage_reached": "unstarted", "log": ["Browser not started"]}

        ctx = target_context or self._page
        t_start = time.time()
        recovery_log: List[str] = []
        recovered = False
        stage_reached = "stage_1_soft_awaken"

        # ── STAGE 1: Soft Awaken & Reactivation ─────────────────────────────
        recovery_log.append("Executing Stage 1: Soft Awaken & Reactivation")
        try:
            if ctx and hasattr(ctx, "evaluate"):
                ctx.evaluate("""() => {
                    try { window.dispatchEvent(new Event('focus')); } catch (e) {}
                    try { window.dispatchEvent(new Event('online')); } catch (e) {}
                    try { document.dispatchEvent(new Event('visibilitychange')); } catch (e) {}
                }""")
        except Exception as e:
            recovery_log.append(f"Stage 1 event dispatch error: {e}")

        # Re-focus and tap input element if available
        if input_locator:
            try:
                if hasattr(input_locator, "focus"):
                    input_locator.focus()
                if hasattr(input_locator, "click"):
                    input_locator.click(timeout=1000)
            except Exception as e:
                recovery_log.append(f"Stage 1 input focus error: {e}")

        # Wait up to 2.5 seconds for transport stabilization
        stabilization_start = time.time()
        while time.time() - stabilization_start < 2.5:
            freshness = self.check_transport_freshness(ctx)
            is_ws_open = False
            if freshness.get("in_page_ws", {}).get("open_count", 0) > 0:
                is_ws_open = True
            elif len(self._active_websockets) > 0:
                latest = self._active_websockets[-1]
                if hasattr(latest, "is_closed") and not latest.is_closed():
                    is_ws_open = True

            if is_ws_open and not freshness.get("ws_disconnected"):
                recovered = True
                self._last_transport_activity = time.time()
                recovery_log.append(f"Stage 1 success: transport open and responsive after {time.time() - stabilization_start:.2f}s")
                break
            time.sleep(0.2)

        # ── STAGE 2: Generic DOM Reconnect / Retry Element ─────────────────
        if not recovered:
            stage_reached = "stage_2_generic_reconnect_button"
            recovery_log.append("Executing Stage 2: Checking generic reconnect/retry controls")
            retry_selectors = [
                'button:has-text("Reconnect")',
                'button:has-text("Retry")',
                'button:has-text("Try again")',
                '[role="button"]:has-text("Reconnect")',
                '[role="button"]:has-text("Retry")',
                '[role="button"]:has-text("Try again")',
            ]
            clicked_retry = False
            for sel in retry_selectors:
                try:
                    if hasattr(ctx, "locator"):
                        loc = ctx.locator(sel)
                        if loc.count() > 0 and loc.first.is_visible():
                            loc.first.click(timeout=2000)
                            clicked_retry = True
                            recovery_log.append(f"Clicked generic reconnect control: {sel}")
                            break
                except Exception:
                    continue

            if clicked_retry:
                retry_start = time.time()
                while time.time() - retry_start < 2.0:
                    freshness = self.check_transport_freshness(ctx)
                    is_ws_open = False
                    if freshness.get("in_page_ws", {}).get("open_count", 0) > 0:
                        is_ws_open = True
                    elif len(self._active_websockets) > 0:
                        latest = self._active_websockets[-1]
                        if hasattr(latest, "is_closed") and not latest.is_closed():
                            is_ws_open = True

                    if is_ws_open and not freshness.get("ws_disconnected"):
                        recovered = True
                        self._last_transport_activity = time.time()
                        recovery_log.append(f"Stage 2 success: transport restored after {time.time() - retry_start:.2f}s")
                        break
                    time.sleep(0.2)

        # ── STAGE 3: If no WebSockets are involved (plain HTTP transport)
        if not recovered:
            freshness_final = self.check_transport_freshness(ctx)
            if not freshness_final.get("has_websockets") and not freshness_final.get("ws_disconnected"):
                recovered = True
                self._last_transport_activity = time.time()
                recovery_log.append("HTTP transport: marked active post-awaken")

        recovery_duration = round(time.time() - t_start, 3)
        return {
            "success": recovered,
            "stage_reached": stage_reached,
            "duration_seconds": recovery_duration,
            "log": recovery_log,
            "final_freshness": self.check_transport_freshness(ctx),
        }

    def send_message(
        self,
        message: str,
        target_hint: Optional[str] = None,
        page_state: Optional[PageState] = None,
    ) -> None:
        if not self._page:
            raise RuntimeError("Browser is not started.")

        target_context = self._get_effective_target()
        input_locator = None
        resolution_strategy = "unknown"

        # Tier 1: Explicit target_hint resolution via resolve_target
        if target_hint:
            res = self.resolve_target(target_hint, page_state)
            if res.is_resolved and res.locator:
                target_context = res.context or target_context
                try:
                    loc = target_context.locator(res.locator)
                    if loc.count() > 0:
                        input_locator = loc.first
                        resolution_strategy = f"Tier 1 (target_hint={target_hint}, locator={res.locator})"
                        if res.is_in_frame and res.context:
                            self._chat_frame = res.context
                except Exception:
                    pass

        # Tier 2: Discovered input candidate from PageState
        if not input_locator and page_state:
            best_cand = self._find_chat_input_candidate(page_state)
            if best_cand:
                res = self.resolve_target(best_cand.id, page_state)
                if res.is_resolved and res.locator:
                    target_context = res.context or target_context
                    try:
                        loc = target_context.locator(res.locator)
                        if loc.count() > 0:
                            input_locator = loc.first
                            resolution_strategy = f"Tier 2 (candidate_id={best_cand.id}, locator={res.locator})"
                            if res.is_in_frame and res.context:
                                self._chat_frame = res.context
                    except Exception:
                        pass

        # Tier 3: Dynamic DOM discovery on target_context
        if not input_locator:
            input_locator = self._discover_input_in_dom(target_context)
            if input_locator:
                resolution_strategy = "Tier 3 (dynamic DOM discovery on target_context)"

        # Tier 4: Dynamic search across all attached frames
        if not input_locator and target_context == self._page:
            for frame in getattr(self._page, "frames", []):
                if frame == getattr(self._page, "main_frame", None):
                    continue
                try:
                    if getattr(frame, "is_detached", lambda: False)():
                        continue
                    loc = self._discover_input_in_dom(frame)
                    if loc:
                        input_locator = loc
                        target_context = frame
                        self._chat_frame = frame
                        resolution_strategy = f"Tier 4 (frame={getattr(frame, 'url', '')})"
                        break
                except Exception:
                    continue

        # Tier 5: Configured legacy input_selector if present
        if not input_locator and self.input_selector:
            try:
                loc = target_context.locator(self.input_selector)
                if loc.count() > 0:
                    input_locator = loc.first
                    resolution_strategy = f"Tier 5 (legacy input_selector={self.input_selector})"
            except Exception:
                pass

        if not input_locator:
            url_str = getattr(target_context, "url", "unknown")
            raise RuntimeError(
                f"Chatbot input element could not be resolved on page '{url_str}'. "
                f"No accessible textbox, textarea, or chat input candidate found across DOM and frames."
            )

        # Baseline bot message capture
        if self._last_bot_message_count == 0 and self.bot_message_selector:
            try:
                bot_elements = target_context.query_selector_all(self.bot_message_selector)
                if bot_elements:
                    self._last_bot_message_count = len(bot_elements)
                    self._last_observed_text = bot_elements[-1].inner_text().strip()
            except Exception:
                pass

        # ── DIAGNOSTICS INSTRUMENTATION ────────────────────────────────────
        input_elem_info = {}
        is_visible = False
        is_enabled = False
        val_before = ""
        try:
            is_visible = input_locator.is_visible()
            is_enabled = input_locator.is_enabled()
            input_elem_info = input_locator.evaluate("""el => ({
                tagName: el.tagName,
                id: el.id,
                name: el.name,
                type: el.type,
                className: el.className,
                placeholder: el.placeholder,
                role: el.getAttribute('role'),
                outerHTML: el.outerHTML ? el.outerHTML.substring(0, 300) : ''
            })""")
            val_before = input_locator.evaluate("el => el.value !== undefined ? el.value : (el.innerText || '')")
        except Exception as e:
            input_elem_info["eval_error"] = str(e)

        def _count_dom_messages():
            try:
                return target_context.evaluate("""() => {
                    const userEls = Array.from(document.querySelectorAll('[class*="user"], [class*="outgoing"], [data-role="user"]')).filter(el => {
                        const s = window.getComputedStyle(el);
                        return s.display !== 'none' && s.visibility !== 'hidden' && el.innerText.trim().length > 0;
                    });
                    const botEls = Array.from(document.querySelectorAll('[class*="bot"], [class*="assistant"], [data-role="assistant"], [data-role="bot"]')).filter(el => {
                        const s = window.getComputedStyle(el);
                        return s.display !== 'none' && s.visibility !== 'hidden' && el.innerText.trim().length > 0;
                    });
                    const allBubbles = Array.from(document.querySelectorAll('[class*="bubble"], [class*="message"], p, div[role="listitem"]')).filter(el => {
                        const s = window.getComputedStyle(el);
                        return s.display !== 'none' && s.visibility !== 'hidden' && el.innerText.trim().length > 0;
                    });
                    return {
                        user_count: userEls.length,
                        bot_count: botEls.length,
                        all_count: allBubbles.length,
                        sample_texts: allBubbles.slice(-4).map(m => m.innerText.trim().substring(0, 80))
                    };
                }""")
            except Exception:
                return {"user_count": -1, "bot_count": -1, "all_count": -1, "sample_texts": []}

        dom_counts_before = _count_dom_messages()
        submissions_before = len(getattr(self, "_api_chat_submissions", []))
        diag_evidence_dir = getattr(self, "_evidence_dir", None)
        curr_step = getattr(self, "_current_step", 0)

        # ── TRANSPORT FRESHNESS & RECOVERY ───────────────────────────────
        freshness_before = self.check_transport_freshness(target_context)
        recovery_attempted = False
        recovery_result: Optional[Dict[str, Any]] = None

        if not freshness_before.get("healthy", True):
            recovery_attempted = True
            recovery_result = self.recover_transport(target_context, input_locator)
            if not recovery_result.get("success", False):
                self.last_send_diagnostics = {
                    "step": curr_step,
                    "1_exact_value": message,
                    "2_input_element": {
                        "resolution_strategy": resolution_strategy,
                        "element_info": input_elem_info,
                    },
                    "3_visible_enabled": {
                        "is_visible": is_visible,
                        "is_enabled": is_enabled,
                    },
                    "4_value_before_typing": val_before,
                    "aborted_without_send": True,
                    "abort_reason": "transport_recovery_failed",
                    "transport_freshness": {
                        "checked": True,
                        "status_before": freshness_before,
                        "recovery_attempted": True,
                        "recovery_result": recovery_result,
                        "idle_seconds_before": freshness_before.get("idle_seconds", 0.0),
                    },
                }
                raise RuntimeError(
                    f"Browser chat transport is unusable and recovery failed "
                    f"({recovery_result.get('stage_reached')}). "
                    f"Send aborted cleanly to prevent connection error or message duplication."
                )

        # Screenshot immediately before send
        before_shot_path = None
        if diag_evidence_dir:
            try:
                p = Path(diag_evidence_dir)
                p.mkdir(parents=True, exist_ok=True)
                b_file = p / f"step_{curr_step:03d}_before_send.png"
                self._page.screenshot(path=str(b_file))
                before_shot_path = str(b_file)
            except Exception:
                pass

        # Snapshot DOM before send to learn existing classes and layout
        self._ws_error_frames = []
        self._attempt_console_error_start_idx = len(getattr(self, "_console_events", None) or [])
        if self._page is not None:
            try:
                self._page.evaluate("() => { window.__chatqa_ws_error_frames = []; }")
            except Exception:
                pass
        self._snapshot_pre_send_dom(target_context)

        # Fill text (with fallback for custom contenteditable / rich-text widgets)
        fill_succeeded = False
        try:
            input_locator.fill(message)
            fill_succeeded = True
        except Exception:
            fill_succeeded = False

        # Value immediately after typing
        val_after = ""
        try:
            val_after = input_locator.evaluate("el => el.value !== undefined ? el.value : (el.innerText || el.textContent || '')")
        except Exception as e:
            val_after = f"error: {e}"

        if (not fill_succeeded or (message and not str(val_after).strip())) and message:
            try:
                input_locator.click(timeout=3000)
                target_context.keyboard.type(message)
                val_after = input_locator.evaluate("el => el.value !== undefined ? el.value : (el.innerText || el.textContent || '')")
            except Exception:
                if not fill_succeeded:
                    raise

        # Submit message: check send button first, otherwise press Enter
        send_clicked = False
        send_mechanism = []
        send_btn_info = {}
        send_btn_locator = self._find_send_button_locator(target_context, page_state)
        if send_btn_locator:
            try:
                send_btn_info = send_btn_locator.evaluate("""el => ({
                    tagName: el.tagName,
                    id: el.id,
                    name: el.name,
                    className: el.className,
                    type: el.type,
                    ariaLabel: el.getAttribute('aria-label'),
                    role: el.getAttribute('role'),
                    outerHTML: el.outerHTML ? el.outerHTML.substring(0, 300) : ''
                })""")
            except Exception as e:
                send_btn_info["eval_error"] = str(e)

        if send_btn_locator:
            try:
                send_btn_locator.click(timeout=3000)
                send_clicked = True
                send_mechanism.append("click")
            except Exception as e:
                send_mechanism.append(f"click_error: {e}")

        if not send_clicked:
            try:
                input_locator.press("Enter")
                send_mechanism.append("Enter (input_locator)")
            except Exception:
                try:
                    target_context.keyboard.press("Enter")
                    send_mechanism.append("Enter (keyboard)")
                except Exception as e:
                    send_mechanism.append(f"enter_error: {e}")

        self._last_transport_activity = time.time()

        # Learn user bubble signature from DOM immediately after send
        self._learn_user_bubble_from_dom(target_context, message)

        # Reset bot message count & observed text baseline for this new user message
        self._last_bot_message_count = 0
        self._last_observed_text = ""

        # Screenshot immediately after send
        after_shot_path = None
        time.sleep(0.3)
        if diag_evidence_dir:
            try:
                p = Path(diag_evidence_dir)
                a_file = p / f"step_{curr_step:03d}_after_send.png"
                self._page.screenshot(path=str(a_file))
                after_shot_path = str(a_file)
            except Exception:
                pass

        dom_counts_after = _count_dom_messages()
        submissions_after = len(getattr(self, "_api_chat_submissions", []))
        submission_count = submissions_after - submissions_before

        self.last_send_diagnostics = {
            "step": curr_step,
            "1_exact_value": message,
            "2_input_element": {
                "resolution_strategy": resolution_strategy,
                "element_info": input_elem_info,
            },
            "3_visible_enabled": {
                "is_visible": is_visible,
                "is_enabled": is_enabled,
            },
            "4_value_before_typing": val_before,
            "5_value_after_typing": val_after,
            "6_send_operation": {
                "send_button_found": send_btn_locator is not None,
                "send_button_info": send_btn_info,
                "send_mechanism": send_mechanism,
            },
            "7_submission_count": submission_count,
            "8_user_nodes_before_after": {
                "before": dom_counts_before.get("user_count"),
                "after": dom_counts_after.get("user_count"),
            },
            "9_bot_nodes_before_after": {
                "before": dom_counts_before.get("bot_count"),
                "after": dom_counts_after.get("bot_count"),
            },
            "all_nodes_before_after": {
                "before": dom_counts_before.get("all_count"),
                "after": dom_counts_after.get("all_count"),
            },
            "10_screenshot_before": before_shot_path,
            "11_screenshot_after": after_shot_path,
            "transport_freshness": {
                "checked": True,
                "status_before": freshness_before,
                "recovery_attempted": recovery_attempted,
                "recovery_result": recovery_result,
                "idle_seconds_before": freshness_before.get("idle_seconds", 0.0),
            },
        }

    _SNAPSHOT_PRE_SEND_SCRIPT = """
    () => {
        if (!window.__chatqa_state) {
            window.__chatqa_state = {
                sendCount: 0,
                userSignatures: [],
                lastUserNode: null,
                lastSentNormalized: '',
                sentHistory: [],
                currentSendId: 0
            };
        }
        const sendId = ++window.__chatqa_state.sendCount;
        window.__chatqa_state.currentSendId = sendId;

        function tagTree(root, sid) {
            try {
                const all = root.querySelectorAll('*');
                for (const el of all) {
                    el.setAttribute('data-chatqa-pre-send', String(sid));
                    if (el.shadowRoot) {
                        tagTree(el.shadowRoot, sid);
                    }
                }
            } catch (e) {}
        }
        tagTree(document, sendId);
        return { sendId: sendId };
    }
    """

    def _snapshot_pre_send_dom(self, context: Any) -> None:
        """Snapshots visible message-like nodes and their classes before sending across target and child frames."""
        targets = [context]
        if self._page is not None:
            main_f = getattr(self._page, "main_frame", None)
            for frame in getattr(self._page, "frames", []):
                if context == self._page and frame == main_f:
                    continue
                if frame not in targets and not getattr(frame, "is_detached", lambda: False)():
                    targets.append(frame)
        for tgt in targets:
            try:
                tgt.evaluate(self._SNAPSHOT_PRE_SEND_SCRIPT)
            except Exception:
                pass

    _LEARN_USER_BUBBLE_SCRIPT = """
    (args) => {
        const rawSent = args.sentText || '';
        function norm(s) {
            return (s || '').toLowerCase().replace(/\\s+/g, ' ').trim();
        }
        function cleanBubbleText(s) {
            let cleaned = norm(s);
            cleaned = cleaned.replace(/^(you|user|me|patient)\\s*:\\s*/i, '');
            cleaned = cleaned.replace(/\\b\\d{1,2}:\\d{2}(:\\d{2})?\\s*(am|pm)?\\b/gi, '');
            cleaned = cleaned.replace(/\\b(today|yesterday)\\s+at\\b/gi, '');
            cleaned = cleaned.replace(/\\b\\(?(sent|delivered|read)\\)?\\b/gi, '');
            return norm(cleaned);
        }

        const sentNorm = norm(rawSent);
        if (!sentNorm) return { found: false };

        if (!window.__chatqa_state) {
            window.__chatqa_state = {
                sendCount: 0,
                userSignatures: [],
                lastUserNode: null,
                lastSentNormalized: '',
                sentHistory: [],
                currentSendId: 0
            };
        }
        const currentSendId = String(window.__chatqa_state.currentSendId || 0);
        window.__chatqa_state.lastSentNormalized = sentNorm;
        window.__chatqa_state.sentHistory.push(sentNorm);

        function findNewNodesWithExactText(root) {
            const results = [];
            try {
                const all = root.querySelectorAll('*');
                for (const el of all) {
                    if (el.shadowRoot) {
                        results.push(...findNewNodesWithExactText(el.shadowRoot));
                    }
                    const tag = el.tagName ? el.tagName.toLowerCase() : '';
                    if (['script', 'style', 'head', 'html', 'body'].includes(tag)) continue;

                    // Must NOT be in pre-send snapshot
                    if (currentSendId !== '0' && el.getAttribute('data-chatqa-pre-send') === currentSendId) {
                        continue;
                    }

                    const rawT = el.innerText || el.textContent || '';
                    if (cleanBubbleText(rawT) === sentNorm) {
                        results.push(el);
                    }
                }
            } catch (e) {}
            return results;
        }

        const matches = findNewNodesWithExactText(document);
        if (matches.length === 0) {
            return { found: false };
        }

        // Among matching new nodes (e.g. row, bubble, paragraph), pick the outermost node
        // so all inner elements (avatars, timestamps, status icons) stay inside lastUserNode
        const outermost = matches.filter(m => !matches.some(other => other !== m && other.contains(m)));
        const userNode = outermost.length > 0 ? outermost[0] : matches[0];
        userNode.setAttribute('data-chatqa-user-node', 'true');
        window.__chatqa_state.lastUserNode = userNode;

        const nodeClasses = Array.from(userNode.classList || []);
        const sig = {
            nodeClasses: nodeClasses,
            tag: userNode.tagName
        };
        window.__chatqa_state.userSignatures.push(sig);

        return {
            found: true,
            tag: userNode.tagName,
            className: userNode.className,
            signature: sig
        };
    }
    """

    def _learn_user_bubble_from_dom(self, context: Any, message: str) -> Dict[str, Any]:
        """
        Polls briefly after send to find the user's bubble in the DOM,
        marks it with data-chatqa-user-node="true", and learns its signature.
        """
        self._last_sent_user_message = message
        start = time.time()
        result = {"found": False}
        while (time.time() - start) < 2.0:
            targets = [context]
            if self._page is not None:
                main_f = getattr(self._page, "main_frame", None)
                for frame in getattr(self._page, "frames", []):
                    if context == self._page and frame == main_f:
                        continue
                    if frame not in targets and not getattr(frame, "is_detached", lambda: False)():
                        targets.append(frame)
            for tgt in targets:
                try:
                    res = tgt.evaluate(self._LEARN_USER_BUBBLE_SCRIPT, {"sentText": message})
                    if res and res.get("found"):
                        return res
                except Exception:
                    pass
            time.sleep(0.15)
        return result

    _STREAMING_OBSERVER_SCRIPT = """
    (args) => {
        const botSelector = args.botSelector || '';
        const containerSelector = args.chatContainerSelector || '';
        const prevBotCount = args.prevBotCount || 0;

        function norm(s) {
            return (s || '').toLowerCase().replace(/\\s+/g, ' ').trim();
        }
        function cleanBubbleText(s) {
            let cleaned = norm(s);
            cleaned = cleaned.replace(/^(you|user|me|patient)\\s*:\\s*/i, '');
            cleaned = cleaned.replace(/\\b\\d{1,2}:\\d{2}(:\\d{2})?\\s*(am|pm)?\\b/gi, '');
            cleaned = cleaned.replace(/\\b(today|yesterday)\\s+at\\b/gi, '');
            cleaned = cleaned.replace(/\\b\\(?(sent|delivered|read)\\)?\\b/gi, '');
            return norm(cleaned);
        }

        const state = window.__chatqa_state || {};
        const currentSendId = String(state.currentSendId || 0);
        const lastSentNorm = state.lastSentNormalized || '';
        const lastUserNode = state.lastUserNode || null;

        // 1. Mutation Observer Tracking
        if (!window.__chatqa_mutation_tracker) {
            window.__chatqa_mutation_tracker = {
                lastMutation: Date.now(),
                count: 0
            };
            let targetNode = null;
            if (containerSelector) {
                try {
                    targetNode = document.querySelector(containerSelector);
                } catch (e) {}
            }
            if (!targetNode) {
                targetNode = document.body || document.documentElement;
            }
            if (targetNode) {
                const observer = new MutationObserver((mutations) => {
                    window.__chatqa_mutation_tracker.lastMutation = Date.now();
                    window.__chatqa_mutation_tracker.count += mutations.length;
                });
                try {
                    observer.observe(targetNode, {
                        childList: true,
                        subtree: true,
                        characterData: true
                    });
                    window.__chatqa_mutation_tracker.observer = observer;
                } catch (e) {}
            }
        }

        const tracker = window.__chatqa_mutation_tracker;
        const quietMs = tracker ? (Date.now() - tracker.lastMutation) : 999999;

        function isVisible(el) {
            if (!el) return false;
            try {
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
                const rect = el.getBoundingClientRect();
                return rect.width > 0 && rect.height > 0;
            } catch (e) {
                return false;
            }
        }

        function isPreSendNode(el) {
            if (!currentSendId || currentSendId === '0') return false;
            return el.getAttribute('data-chatqa-pre-send') === currentSendId;
        }

        function hasExplicitBotMarker(el) {
            if (!el || !el.getAttribute) return false;
            const roleAttr = (
                el.getAttribute('data-role') ||
                el.getAttribute('data-author') ||
                el.getAttribute('data-message-author') ||
                el.getAttribute('data-sender') ||
                ''
            ).toLowerCase();
            if (roleAttr === 'assistant' || roleAttr === 'bot' || roleAttr === 'agent' || roleAttr === 'ai') {
                return true;
            }
            const originAttr = (
                el.getAttribute('data-lk-message-origin') ||
                el.getAttribute('data-message-origin') ||
                el.getAttribute('data-origin') ||
                ''
            ).toLowerCase();
            if (originAttr === 'remote' || originAttr === 'assistant' || originAttr === 'bot' || originAttr === 'agent' || originAttr === 'ai') {
                return true;
            }
            const cls = (el.className || '').toString().toLowerCase();
            return /(^|[-_\\s])(bot|assistant|bot-message|assistant-message|chat-message-bot|bot-bubble|assistant-bubble|bot-row|ai-message)([-_\\s]|$)/.test(cls);
        }

        function hasDirectUserMarker(node) {
            if (!node || !node.getAttribute) return false;
            if (node.hasAttribute('data-chatqa-user-node')) return true;
            const roleAttr = (
                node.getAttribute('data-role') ||
                node.getAttribute('data-author') ||
                node.getAttribute('data-message-author') ||
                node.getAttribute('data-sender') ||
                node.getAttribute('data-from') ||
                ''
            ).toLowerCase();
            if (roleAttr === 'user' || roleAttr === 'human' || roleAttr === 'visitor' || roleAttr === 'customer' || roleAttr === 'patient') {
                return true;
            }
            const originAttr = (
                node.getAttribute('data-lk-message-origin') ||
                node.getAttribute('data-message-origin') ||
                node.getAttribute('data-origin') ||
                ''
            ).toLowerCase();
            if (originAttr === 'local' || originAttr === 'user' || originAttr === 'human' || originAttr === 'visitor' || originAttr === 'customer' || originAttr === 'patient') {
                return true;
            }
            if (hasExplicitBotMarker(node)) return false;
            const cls = (node.className || '').toString().toLowerCase();
            return /(^|[-_\\s])(user|outgoing|visitor|customer|user-row|user-turn|user-msg|user-message|user-bubble|from-user|is-user)([-_\\s]|$)/.test(cls);
        }

        function isUserNode(el) {
            if (!el) return false;
            if (el.hasAttribute && el.hasAttribute('data-chatqa-user-node')) return true;
            if (lastUserNode && (el === lastUserNode || lastUserNode.contains(el))) return true;

            if (hasExplicitBotMarker(el)) return false;
            if (hasDirectUserMarker(el)) return true;

            let anc = el.parentElement;
            let hop = 0;
            while (anc && hop < 3 && anc !== document.body && anc !== document.documentElement) {
                if (anc.hasAttribute && anc.hasAttribute('data-chatqa-user-node')) return true;
                if (hasExplicitBotMarker(anc)) return false;
                if (hasDirectUserMarker(anc)) {
                    const hasBotChild = anc.querySelector && anc.querySelector('[data-role="assistant"], [data-author="bot"], [data-author="assistant"], .bot, .assistant, .bot-message, .assistant-message');
                    if (!hasBotChild) return true;
                }
                anc = anc.parentElement;
                hop++;
            }

            // Strict text equality check after stripping decorations (NO containment!)
            const rawT = el.innerText || el.textContent || '';
            if (lastSentNorm && cleanBubbleText(rawT) === lastSentNorm) {
                return true;
            }
            return false;
        }

        let effectiveUserNode = (lastUserNode && document.contains(lastUserNode)) ? lastUserNode : null;
        if (!effectiveUserNode) {
            try {
                const domUsers = Array.from(document.querySelectorAll('*')).filter(el => isVisible(el) && hasDirectUserMarker(el));
                if (domUsers.length > 0) {
                    const outermostUsers = domUsers.filter(u => !domUsers.some(o => o !== u && o.contains(u)));
                    effectiveUserNode = outermostUsers.length > 0 ? outermostUsers[outermostUsers.length - 1] : domUsers[domUsers.length - 1];
                }
            } catch (e) {}
        }

        function satisfiesOrderRule(el) {
            if (!effectiveUserNode) return true;
            try {
                if (el === effectiveUserNode) return false;
                if (effectiveUserNode.contains(el)) return false;
                if (el.contains(effectiveUserNode)) return false;
                const pos = effectiveUserNode.compareDocumentPosition(el);
                if (pos & Node.DOCUMENT_POSITION_FOLLOWING) {
                    return true;
                }
                if (pos & Node.DOCUMENT_POSITION_DISCONNECTED) {
                    return true;
                }
                return false;
            } catch (e) {
                return true;
            }
        }

        function isInsidePageChrome(el) {
            if (!el || !el.closest) return false;
            if (hasExplicitBotMarker(el)) return false;
            try {
                const chromeAnc = el.closest(
                    'nav, aside, footer, form, [role="navigation"], [role="complementary"], [role="banner"], [role="contentinfo"], [role="toolbar"], [aria-label*="controls" i], [aria-label*="toolbar" i]'
                );
                if (chromeAnc && !hasExplicitBotMarker(chromeAnc)) {
                    return true;
                }
                const headerAnc = el.closest('header');
                if (
                    headerAnc &&
                    !hasExplicitBotMarker(headerAnc) &&
                    !headerAnc.closest('li, [role="listitem"], [data-lk-message-origin], [data-message-origin], [data-role], [class*="message" i], [class*="bubble" i]')
                ) {
                    return true;
                }
            } catch (e) {}
            return false;
        }

        function isLayoutWrapper(el) {
            if (!el || !el.querySelector) return false;
            try {
                if (el.querySelector('nav, aside, main, footer, form, input, textarea, [contenteditable="true"], [role="navigation"], [role="complementary"]')) {
                    return true;
                }
            } catch (e) {}
            return false;
        }

        function collectElements(root, currentDepth = 0) {
            let items = [];
            try {
                let searchTarget = root;
                if (containerSelector && currentDepth === 0) {
                    try {
                        const c = root.querySelector(containerSelector);
                        if (c) searchTarget = c;
                    } catch (e) {}
                }

                let els = [];
                if (botSelector && botSelector !== '.message.bot') {
                    els = Array.from(searchTarget.querySelectorAll(botSelector)).filter(isVisible);
                }
                if (els.length === 0) {
                    const genericBotSelectors = [
                        '[data-role="assistant"]',
                        '[data-author="assistant"]',
                        '[data-author="bot"]',
                        '[data-message-author="bot"]',
                        '[data-lk-message-origin="remote"]',
                        '[data-message-origin="remote"]',
                        '[data-origin="remote"]',
                        '.bot',
                        '.assistant',
                        '.bot-message',
                        '.assistant-message',
                        '.chat-message-bot',
                        '[class*="bubble"]:not([class*="user"]):not([class*="outgoing"])',
                        '[class*="message"]:not([class*="user"]):not([class*="outgoing"])',
                        '.message-bubble',
                        '.chat-msg',
                        '[role="listitem"]',
                        'div',
                        'p'
                    ];
                    for (const gSel of genericBotSelectors) {
                        try {
                            const found = Array.from(searchTarget.querySelectorAll(gSel)).filter(e => {
                                const tag = e.tagName.toLowerCase();
                                if (['button', 'input', 'textarea', 'select', 'label'].includes(tag)) return false;
                                if (isAvatarOrBadgeElement(e)) return false;
                                if (isInsidePageChrome(e) || isLayoutWrapper(e)) return false;
                                const t = extractMessageBodyText(e);
                                return t.length > 0 && isVisible(e) && !isPreSendNode(e) && !isUserNode(e) && satisfiesOrderRule(e);
                            });
                            if (found.length > 0) {
                                els = found;
                                break;
                            }
                        } catch (e) {}
                    }
                }

                const all = searchTarget.querySelectorAll('*');
                for (const n of all) {
                    if (n.shadowRoot) {
                        items.push(...collectElements(n.shadowRoot, currentDepth + 1));
                    }
                }
                els.forEach(el => items.push({ el: el, depth: currentDepth }));
            } catch (e) {}
            return items;
        }

        // Typing indicators (including inside open Shadow DOMs)
        const typingSelectors = [
            '[aria-busy="true"]',
            '[data-typing]',
            '[data-loading]',
            '[data-streaming="true"]',
            '.typing',
            '.typing-indicator',
            '.loading-dots',
            '.dot-flashing',
            '.typing-bubble',
            '[class*="typing" i]',
            '[class*="loading-dots" i]',
            '[class*="dot-flashing" i]',
            '[class*="thinking" i]',
            '[aria-label*="typing" i]',
            '[aria-label*="loading" i]'
        ];

        function isAvatarOrBadgeElement(el) {
            if (!el || !el.tagName) return false;
            const cls = (el.className || '').toString().toLowerCase();
            if (
                cls.includes('avatar') ||
                cls.includes('badge') ||
                cls.includes('sender-icon') ||
                cls.includes('bot-icon') ||
                cls.includes('author-icon') ||
                cls.includes('profile-icon')
            ) {
                return true;
            }
            if (el.hasAttribute && (el.hasAttribute('data-avatar') || el.hasAttribute('data-badge'))) {
                return true;
            }
            return false;
        }

        function isDirectTypingElement(el) {
            if (!el || !el.tagName) return false;
            const tag = el.tagName.toLowerCase();
            if (['html', 'body', 'input', 'textarea', 'form'].includes(tag)) return false;
            for (const sel of typingSelectors) {
                try {
                    if (el.matches && el.matches(sel)) return true;
                } catch (e) {}
            }
            return false;
        }

        function hasExcludedSubtree(el) {
            if (!el || !el.querySelector) return false;
            try {
                if (
                    el.querySelector(
                        '[class*="avatar" i], [class*="badge" i], [class*="sender-icon" i], ' +
                        '[class*="bot-icon" i], [class*="author-icon" i], [class*="profile-icon" i], ' +
                        '[data-avatar], [data-badge], header, [class*="opacity-0"]'
                    )
                ) {
                    return true;
                }
                for (const sel of typingSelectors) {
                    if (el.querySelector(sel)) return true;
                }
            } catch (e) {}
            return false;
        }

        const _blockTags = new Set([
            'DIV', 'P', 'LI', 'UL', 'OL', 'SECTION', 'ARTICLE',
            'BLOCKQUOTE', 'PRE', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6'
        ]);

        function _walkCleanText(node) {
            if (!node) return '';
            if (node.nodeType === Node.TEXT_NODE) {
                return node.nodeValue || '';
            }
            if (node.nodeType !== Node.ELEMENT_NODE) return '';
            if (node.tagName === 'BR') return '\\n';
            if (isAvatarOrBadgeElement(node)) return '';
            if (isDirectTypingElement(node) && isPurePlaceholderText(node.innerText)) return '';
            if (!isVisible(node)) return '';
            if (!hasExcludedSubtree(node)) {
                return node.innerText || '';
            }
            const parts = [];
            for (const child of Array.from(node.childNodes)) {
                const sub = _walkCleanText(child);
                if (!sub) continue;
                const isBlock = child.nodeType === Node.ELEMENT_NODE && _blockTags.has(child.tagName);
                if (isBlock && parts.length > 0 && !parts[parts.length - 1].endsWith('\\n')) {
                    parts.push('\\n');
                }
                parts.push(sub);
                if (isBlock && !sub.endsWith('\\n')) {
                    parts.push('\\n');
                }
            }
            return parts.join('');
        }

        function extractMessageBodyText(el) {
            if (!el || isAvatarOrBadgeElement(el)) return '';
            return (_walkCleanText(el) || '').trim();
        }

        function isPurePlaceholderText(txt) {
            const lower = (txt || '').trim().toLowerCase();
            return lower === '' || lower === '...' || lower === '…' || lower === 'typing' || lower === 'typing...';
        }

        const rawCandidates = collectElements(document, 0);

        // Filter valid candidates
        const validCandidates = rawCandidates.filter(item => {
            const el = item.el;
            if (!isVisible(el)) return false;
            if (isAvatarOrBadgeElement(el)) return false;
            if (!hasExplicitBotMarker(el) && (isInsidePageChrome(el) || isLayoutWrapper(el))) return false;
            const text = extractMessageBodyText(el);
            if (!text) return false;

            // Must NOT be in pre-send snapshot
            if (isPreSendNode(el)) return false;

            // Must NOT be user node (strict equality, no containment)
            if (isUserNode(el)) return false;

            // Must appear after user node in DOM order
            if (!satisfiesOrderRule(el)) return false;

            return true;
        });

        // Dedupe nested matches (keep multi-paragraph and lists as ONE message)
        const leafTags = new Set(['p', 'li', 'ul', 'ol', 'span', 'b', 'i', 'strong', 'em', 'small', 'code', 'pre', 'blockquote', 'a', 'label']);

        // Drop leaf elements whose parent/ancestor candidate exists in validCandidates so parent stays ONE message
        let filteredCandidates = validCandidates.filter(item => {
            const el = item.el;
            const tag = el.tagName ? el.tagName.toLowerCase() : '';
            if (leafTags.has(tag)) {
                const hasAncestorCand = validCandidates.some(other => other.el !== el && other.el.contains(el));
                if (hasAncestorCand) return false;
            }
            return true;
        });

        // Drop outer row wrappers if an inner message bubble exists
        const dedupedEls = filteredCandidates.filter((item, idx) => {
            const el = item.el;
            for (let j = 0; j < filteredCandidates.length; j++) {
                if (idx !== j) {
                    const other = filteredCandidates[j].el;
                    if (el.contains(other)) {
                        const otherCls = (other.className || '').toString().toLowerCase();
                        const isOtherBubble = otherCls.includes('bubble') || otherCls.includes('message') || otherCls.includes('content') || (other.getAttribute && other.getAttribute('data-role') === 'assistant');
                        if (isOtherBubble) {
                            return false; // drop outer row wrapper
                        }
                    }
                }
            }
            return true;
        });

        // Drop any remaining descendant inside another remaining candidate so single bubbles with inner divs are not duplicated
        const topBotEls = dedupedEls.filter((item, idx) =>
            !dedupedEls.some((other, j) => idx !== j && other.el.contains(item.el))
        );

        function hasVisibleTypingInRoot(root) {
            try {
                for (const sel of typingSelectors) {
                    const els = root.querySelectorAll(sel);
                    for (const el of els) {
                        const tag = (el.tagName || '').toLowerCase();
                        if (['html', 'body', 'input', 'textarea', 'form'].includes(tag)) continue;
                        if (isVisible(el)) return true;
                    }
                }
                const all = root.querySelectorAll('*');
                for (const n of all) {
                    if (n.shadowRoot && hasVisibleTypingInRoot(n.shadowRoot)) return true;
                }
            } catch (e) {}
            return false;
        }
        let globalTyping = hasVisibleTypingInRoot(document);

        function elementMatchesTyping(el) {
            for (const sel of typingSelectors) {
                try {
                    if (el.matches && el.matches(sel)) return true;
                    if (el.querySelector && el.querySelector(sel)) return true;
                } catch (e) {}
            }
            return false;
        }

        const rawCount = validCandidates.length;
        const botCount = topBotEls.length;
        let turnBotEls = topBotEls;

        if (effectiveUserNode && botCount > 1) {
            const afterUser = topBotEls.filter(item => satisfiesOrderRule(item.el));
            if (afterUser.length > 0) {
                turnBotEls = afterUser;
            }
        } else if (currentSendId === '0' && botCount > 1 && prevBotCount > 0) {
            turnBotEls = botCount > prevBotCount ? topBotEls.slice(prevBotCount) : topBotEls;
        }

        let latestIsTyping = globalTyping;
        let latestIsPurePlaceholder = false;
        let shadowDepth = 0;
        let explicitBotRole = false;
        let allTexts = [];

        if (turnBotEls.length > 0) {
            const lastEl = turnBotEls[turnBotEls.length - 1].el;
            shadowDepth = turnBotEls[turnBotEls.length - 1].depth || 0;
            if (elementMatchesTyping(lastEl)) {
                latestIsTyping = true;
            }
            explicitBotRole = turnBotEls.some(item => hasExplicitBotMarker(item.el));

            const nonPlaceholderTexts = turnBotEls
                .filter(item => {
                    const bodyTxt = extractMessageBodyText(item.el);
                    return !(elementMatchesTyping(item.el) && isPurePlaceholderText(bodyTxt));
                })
                .map(item => extractMessageBodyText(item.el))
                .filter(Boolean);

            if (nonPlaceholderTexts.length > 0) {
                allTexts = nonPlaceholderTexts;
            } else {
                const rawLast = extractMessageBodyText(lastEl);
                if (rawLast) allTexts = [rawLast];
                if (latestIsTyping && isPurePlaceholderText(rawLast)) {
                    latestIsPurePlaceholder = true;
                }
            }
        }

        const latestText = allTexts.join('\\n\\n');
        if (latestIsTyping && isPurePlaceholderText(latestText)) {
            latestIsPurePlaceholder = true;
        }

        return {
            botCount: botCount,
            rawCandidateCount: rawCount,
            dedupedBotCount: botCount,
            latestText: latestText,
            messages: allTexts,
            explicitBotRole: explicitBotRole,
            latestIsTyping: latestIsTyping,
            latestIsPurePlaceholder: latestIsPurePlaceholder,
            typingIndicatorPresent: globalTyping || latestIsTyping,
            quietMs: quietMs,
            shadowDepth: shadowDepth
        };
    }
    """

    def _cleanup_mutation_tracker(self, target: Any) -> None:
        try:
            target.evaluate("""() => {
                if (window.__chatqa_mutation_tracker) {
                    try {
                        if (window.__chatqa_mutation_tracker.observer) {
                            window.__chatqa_mutation_tracker.observer.disconnect();
                        }
                    } catch (e) {}
                    try {
                        delete window.__chatqa_mutation_tracker;
                    } catch (e) {}
                }
            }""")
        except Exception:
            pass

    def observe_response(
        self,
        timeout_seconds: Optional[float] = None,
        config: Optional[StreamingResponseConfig] = None,
    ) -> StreamingResponseResult:
        """
        Universal streaming-response stabilization observer.
        Detects initial response, tracks incremental text growth, checks typing
        indicator clearance, and waits for DOM mutations to settle within a
        configurable quiet window. Supports top-level pages, iframes, nested iframes,
        and open Shadow DOM.
        """
        if not self._page:
            raise RuntimeError("Browser is not started. Call start() first.")

        # Determine effective streaming configuration
        if config is not None:
            cfg = config.model_copy()
            if timeout_seconds is not None:
                cfg.initial_response_timeout = timeout_seconds
        else:
            cfg = self.streaming_config.model_copy()
            # AUTO-WAIT default: 30 seconds
            default_to = timeout_seconds if timeout_seconds is not None else 30.0
            cfg.initial_response_timeout = default_to
            cfg.max_total_timeout = max(default_to, cfg.max_total_timeout)

        target = self._get_effective_target()
        start_time = time.time()
        prev_count = self._last_bot_message_count
        prev_text = self._last_observed_text

        initial_response_detected = False
        detected_text = ""
        detected_messages: list[str] = []
        last_change_time: Optional[float] = None
        stability_duration = 0.0
        final_shadow_depth = 0
        is_typing_flag = False
        mutation_quiet_flag = False

        while True:
            now = time.time()
            elapsed = now - start_time

            # Absolute timeout ceiling
            if elapsed >= cfg.max_total_timeout:
                break

            # Initial response timeout (if nothing detected yet)
            if not initial_response_detected and elapsed >= cfg.initial_response_timeout:
                break

            eval_data = None
            eval_args = {
                "botSelector": self.bot_message_selector,
                "chatContainerSelector": self.chat_container_selector,
                "prevBotCount": prev_count,
            }
            try:
                eval_data = target.evaluate(
                    self._STREAMING_OBSERVER_SCRIPT,
                    eval_args,
                )
            except Exception:
                target = self._get_effective_target()
                try:
                    eval_data = target.evaluate(
                        self._STREAMING_OBSERVER_SCRIPT,
                        eval_args,
                    )
                except Exception:
                    pass

            if not eval_data:
                time.sleep(cfg.poll_interval)
                continue

            bot_count = eval_data.get("botCount", 0)
            latest_text = eval_data.get("latestText", "")
            latest_messages = eval_data.get("messages") or ([latest_text] if latest_text else [])
            explicit_bot_role = eval_data.get("explicitBotRole", False)
            latest_is_pure_placeholder = eval_data.get("latestIsPurePlaceholder", False)
            typing_indicator_present = eval_data.get("typingIndicatorPresent", False)
            quiet_ms = eval_data.get("quietMs", 999999)
            shadow_depth = eval_data.get("shadowDepth", 0)

            # Frame fallback: if target has 0 bot messages and is main page, search child frames
            if bot_count == 0 and target == self._page:
                for frame in getattr(self._page, "frames", []):
                    if frame == getattr(self._page, "main_frame", None):
                        continue
                    try:
                        if getattr(frame, "is_detached", lambda: False)():
                            continue
                        f_eval = frame.evaluate(
                            self._STREAMING_OBSERVER_SCRIPT,
                            eval_args,
                        )
                        if f_eval and f_eval.get("botCount", 0) > 0:
                            target = frame
                            self._chat_frame = frame
                            eval_data = f_eval
                            bot_count = eval_data.get("botCount", 0)
                            latest_text = eval_data.get("latestText", "")
                            latest_messages = eval_data.get("messages") or ([latest_text] if latest_text else [])
                            explicit_bot_role = eval_data.get("explicitBotRole", False)
                            latest_is_pure_placeholder = eval_data.get("latestIsPurePlaceholder", False)
                            typing_indicator_present = eval_data.get("typingIndicatorPresent", False)
                            quiet_ms = eval_data.get("quietMs", 999999)
                            shadow_depth = eval_data.get("shadowDepth", 0)
                            break
                    except Exception:
                        continue

            is_typing_flag = typing_indicator_present
            mutation_quiet_flag = quiet_ms >= (cfg.dom_quiet_window * 1000.0)

            # Check if there is a new or updated response candidate
            # In node-identity snapshotting: bot_count is the number of response candidates
            # that appeared AFTER the current send (not present in pre-send snapshot).
            has_candidate = False
            if bot_count > 0:
                has_candidate = True
            elif bot_count > prev_count:
                has_candidate = True
            elif bot_count == prev_count and bot_count > 0:
                if prev_count == 0 or latest_text != prev_text:
                    has_candidate = True

            # Normalized echo filter (only when candidate lacks an explicit bot marker)
            last_sent = getattr(self, "_last_sent_user_message", "")
            if last_sent and latest_text and not explicit_bot_role:
                norm_sent = " ".join(last_sent.lower().strip().split())
                norm_resp = " ".join(latest_text.lower().strip().split())
                if norm_sent == norm_resp:
                    has_candidate = False


            def _is_avatar_like_token(val: str) -> bool:
                s = (val or "").strip()
                if not s:
                    return True
                if len(s) <= 1 and s.isalpha():
                    return True
                if s.upper() in ("AI", "BOT", "ASSISTANT"):
                    return True
                return False

            # Never register or return a single-letter or avatar-like token while typing indicator is visible
            if typing_indicator_present and _is_avatar_like_token(latest_text):
                latest_is_pure_placeholder = True

            # Register arrival or update of candidate text (filtering pure placeholders like '...')
            if has_candidate and not latest_is_pure_placeholder and latest_text:
                if not initial_response_detected:
                    initial_response_detected = True
                    detected_text = latest_text
                    detected_messages = list(latest_messages)
                    last_change_time = now
                    final_shadow_depth = shadow_depth
                else:
                    if latest_text != detected_text:
                        detected_text = latest_text
                        detected_messages = list(latest_messages)
                        last_change_time = now
                        final_shadow_depth = shadow_depth

            # Check for stabilization
            if initial_response_detected and last_change_time is not None:
                current_stability = now - last_change_time
                stability_duration = current_stability

                # Stabilization condition:
                # 1. No typing indicator is present
                # AND
                # 2. Either DOM mutations settled for dom_quiet_window (ideal)
                #    OR text has been completely stable without changes for an adaptive window
                #    (at least max(cfg.stability_window, 1.2s)), even if background mutations continue.
                text_stable_with_mutations = (
                    current_stability >= cfg.stability_window and mutation_quiet_flag
                )
                text_stable_adaptive = (
                    current_stability >= max(cfg.stability_window, 1.2)
                )

                if not typing_indicator_present and (text_stable_with_mutations or text_stable_adaptive):
                    self._last_bot_message_count = bot_count
                    self._last_observed_text = detected_text
                    self._cleanup_mutation_tracker(target)

                    frame_depth = self._get_frame_depth(target)
                    timestamp_str = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    dom_snapshot = self.get_dom_snapshot()

                    return StreamingResponseResult(
                        text=detected_text,
                        dom_snapshot=dom_snapshot,
                        timestamp=timestamp_str,
                        is_typing=False,
                        error=None,
                        is_complete=True,
                        timed_out=False,
                        elapsed_seconds=round(time.time() - start_time, 3),
                        stability_duration=round(stability_duration, 3),
                        initial_response_detected=True,
                        typing_indicator_present=False,
                        mutation_quiet=mutation_quiet_flag,
                        frame_depth=frame_depth,
                        shadow_depth=final_shadow_depth,
                        messages=detected_messages,
                    )

            time.sleep(cfg.poll_interval)

        # Timeout reached
        self._cleanup_mutation_tracker(target)
        frame_depth = self._get_frame_depth(target)
        timestamp_str = datetime.datetime.now(datetime.timezone.utc).isoformat()
        dom_snapshot = self.get_dom_snapshot()
        elapsed_total = round(time.time() - start_time, 3)

        # If text arrived, is substantive, typing indicator cleared, and text was stable for stability_window,
        # complete successfully rather than failing on non-chat background DOM mutations.
        if (
            initial_response_detected
            and detected_text
            and not typing_indicator_present
            and last_change_time is not None
            and (now - last_change_time) >= cfg.stability_window
        ):
            self._last_bot_message_count = bot_count
            self._last_observed_text = detected_text
            return StreamingResponseResult(
                text=detected_text,
                dom_snapshot=dom_snapshot,
                timestamp=timestamp_str,
                is_typing=False,
                error=None,
                is_complete=True,
                timed_out=False,
                elapsed_seconds=elapsed_total,
                stability_duration=round(stability_duration, 3),
                initial_response_detected=True,
                typing_indicator_present=False,
                mutation_quiet=mutation_quiet_flag,
                frame_depth=frame_depth,
                shadow_depth=final_shadow_depth,
                messages=detected_messages,
            )

        if not initial_response_detected:
            error_msg = f"Timeout waiting for chatbot initial response after {cfg.initial_response_timeout}s"
        elif typing_indicator_present:
            error_msg = f"Timeout: Chatbot response incomplete because typing indicator remained active after {elapsed_total}s"
        elif not mutation_quiet_flag:
            error_msg = f"Timeout: Chatbot response incomplete because DOM mutations did not settle after {elapsed_total}s"
        else:
            error_msg = f"Timeout: Chatbot response did not stabilize within {cfg.max_total_timeout}s"

        return StreamingResponseResult(
            text=detected_text,
            dom_snapshot=dom_snapshot,
            timestamp=timestamp_str,
            is_typing=is_typing_flag,
            error=error_msg,
            is_complete=False,
            timed_out=True,
            elapsed_seconds=elapsed_total,
            stability_duration=round(stability_duration, 3),
            initial_response_detected=initial_response_detected,
            typing_indicator_present=is_typing_flag,
            mutation_quiet=mutation_quiet_flag,
            frame_depth=frame_depth,
            shadow_depth=final_shadow_depth,
            messages=detected_messages,
        )

    def authenticate_form(
        self,
        username: str,
        password: str,
        username_selector: Optional[str] = None,
        password_selector: Optional[str] = None,
        submit_selector: Optional[str] = None,
    ) -> bool:
        """
        Generic authorized form authentication injection (Requirement 7).
        Locates username/email and password fields generically if explicit
        selectors are not provided, fills them, and submits without exposing
        secrets in logs or exceptions.
        """
        if not self._page:
            raise RuntimeError("Browser is not started.")

        target = self._get_effective_target() or self._page

        pwd_sel = password_selector or 'input[type="password"]'
        user_sel = username_selector
        if not user_sel:
            for candidate in [
                'input[type="email"]',
                'input[name*="user" i]',
                'input[name*="login" i]',
                'input[name*="email" i]',
                'input[autocomplete="username"]',
                'input[placeholder*="user" i]',
                'input[placeholder*="email" i]',
                'input[type="text"]',
            ]:
                try:
                    if target.query_selector(candidate):
                        user_sel = candidate
                        break
                except Exception:
                    continue

        if not user_sel:
            user_sel = 'input[type="text"]'

        try:
            target.fill(user_sel, username)
            target.fill(pwd_sel, password)

            btn_sel = submit_selector
            if not btn_sel:
                for candidate_btn in [
                    'button[type="submit"]',
                    'input[type="submit"]',
                    'button:has-text("Sign in")',
                    'button:has-text("Log in")',
                    'button:has-text("Submit")',
                ]:
                    try:
                        if target.query_selector(candidate_btn):
                            btn_sel = candidate_btn
                            break
                    except Exception:
                        continue

            if btn_sel:
                target.click(btn_sel)
            else:
                target.press(pwd_sel, "Enter")

            if hasattr(self._page, "wait_for_timeout"):
                self._page.wait_for_timeout(500)
            return True
        except Exception:
            return False

    def capture_screenshot(self, mask_passwords: bool = True) -> bytes:
        """
        Capture screenshot of current page, masking password inputs where supported.
        """
        if not self._page:
            raise RuntimeError("Browser is not started.")
        if mask_passwords and hasattr(self._page, "locator"):
            try:
                pw_locators = self._page.locator('input[type="password"]')
                if hasattr(pw_locators, "count") and pw_locators.count() > 0:
                    return self._page.screenshot(full_page=True, mask=[pw_locators])
            except Exception:
                pass
        return self._page.screenshot(full_page=True)

    def get_dom_snapshot(self) -> str:
        """
        Retrieve sanitized snapshot of the chat DOM container, masking password values.
        """
        import re
        if not self._page:
            return ""
        try:
            target = self._get_effective_target()
            container = target.query_selector(self.chat_container_selector) if self.chat_container_selector else None
            raw = container.inner_html() if container else target.content()
            sanitized = re.sub(r'(type=["\']password["\'][^>]*value=["\'])[^"\']*(["\'])', r'\1[REDACTED]\2', raw)
            return sanitized
        except Exception:
            return ""
