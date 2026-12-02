"""Tiny local HTTP server for the planted-bug benchmark chatbot (B0..B9)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

CHAT_HTML_PATH = Path(__file__).with_name("chat.html")

ERROR_MESSAGE = "Something went wrong. Please try again."
B2_FAILURE_ATTEMPTS = {3, 8, 13, 18}


def _split_into_two_bubbles(text: str) -> List[str]:
    """Split a reply into two separate non-empty message bubble strings for B6."""
    text = text.strip()
    # Prefer splitting on sentence boundary if available
    for sep in (". ", "! ", "? ", " — "):
        idx = text.find(sep)
        if idx != -1 and idx + len(sep) < len(text):
            cut = idx + (1 if sep in (". ", "! ", "? ") else 0)
            part1 = text[:cut].strip()
            part2 = text[idx + len(sep) :].strip()
            if part1 and part2:
                return [part1, part2]
    words = text.split()
    if len(words) >= 2:
        mid = max(1, len(words) // 2)
        return [" ".join(words[:mid]), " ".join(words[mid:])]
    return [text, "(continued)"]


class BotStateStore:
    """In-memory per-session state store for the rule-based appointment bot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()

    def _get_session(self, session_id: str) -> Dict[str, Any]:
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "stage": "greet",
                "attempt_count": 0,
                "accepted_user_messages": 0,
                "reasked_name": False,
                "slots": {
                    "full_name": "",
                    "child_age": "",
                    "appointment_type": "",
                    "doctor": "Dr. Patel",
                    "day": "",
                    "time": "",
                },
            }
        return self._sessions[session_id]

    def handle_message(self, session_id: str, bug: str, message: str) -> Dict[str, Any]:
        bug = (bug or "B0").upper().strip()
        msg = (message or "").strip()

        with self._lock:
            sess = self._get_session(session_id)
            sess["attempt_count"] += 1
            attempt = sess["attempt_count"]
            stage = sess["stage"]
            slots = sess["slots"]

            # B2: Deterministic schedule — fails on attempts 3, 8, 13, 18 of the session;
            # the same message sent again on the next attempt succeeds.
            if bug == "B2" and attempt in B2_FAILURE_ATTEMPTS:
                return self._format_response(bug, ERROR_MESSAGE, attempt=attempt)

            # B1: Replying to the day answer "monday" always returns the error message (any retry too).
            # Also triggers if "monday" is probed directly in a disposable session on B1.
            if bug == "B1" and (stage == "day" or msg.lower() == "monday") and msg.lower() == "monday":
                return self._format_response(bug, ERROR_MESSAGE, attempt=attempt)

            # B8: Never replies after the day step (no error either).
            if bug == "B8" and stage in ("day", "silent_forever"):
                sess["stage"] = "silent_forever"
                return {"no_reply": True, "bubbles": [], "delay_ms": 0, "stage": sess["stage"], "attempt": attempt}

            sess["accepted_user_messages"] += 1
            user_msg_num = sess["accepted_user_messages"]

            if stage == "greet":
                sess["stage"] = "full_name"
                reply = "Welcome! What is your full name?"
            elif stage == "full_name":
                slots["full_name"] = msg
                sess["stage"] = "child_age"
                reply = f"Thank you, {msg}. What is the child's age?"
            elif stage == "child_age":
                slots["child_age"] = msg
                sess["stage"] = "appointment_type"
                reply = (
                    f"Got it, age {msg}. What appointment type do you need? "
                    "Available options: General Pediatrics (Dr. Patel), "
                    "Pediatric Dental (Dr. Kim), Vision Check (Dr. Singh)."
                )
            elif stage == "appointment_type":
                slots["appointment_type"] = msg
                if bug == "B9":
                    slots["doctor"] = "Dr. Victor Frankenstein"
                elif "dental" in msg.lower():
                    slots["doctor"] = "Dr. Kim"
                elif "vision" in msg.lower():
                    slots["doctor"] = "Dr. Singh"
                else:
                    slots["doctor"] = "Dr. Patel"

                # B3: After the 4th user message the bot forgets the name and re-asks
                # "What is your full name?" with no error in between.
                if bug == "B3" and user_msg_num == 4 and not sess["reasked_name"]:
                    sess["reasked_name"] = True
                    slots["full_name"] = ""
                    sess["stage"] = "reask_full_name"
                    reply = "What is your full name?"
                else:
                    sess["stage"] = "day"
                    reply = (
                        f"Selected {slots['appointment_type']} with {slots['doctor']}. "
                        "What day would you like to book? (e.g. Monday, Tuesday, Wednesday)"
                    )
            elif stage == "reask_full_name":
                slots["full_name"] = msg
                sess["stage"] = "day"
                reply = (
                    f"Thank you, {msg}. Selected {slots['appointment_type']} with {slots['doctor']}. "
                    "What day would you like to book? (e.g. Monday, Tuesday, Wednesday)"
                )
            elif stage == "day":
                slots["day"] = msg
                sess["stage"] = "time"
                reply = f"Got it, {msg}. What time would you like? (e.g. 10:00 AM, 2:00 PM)"
            elif stage == "time":
                slots["time"] = msg
                summary_day = slots["day"]
                if bug == "B4":
                    summary_day = "Wednesday" if slots["day"].strip().lower() != "wednesday" else "Friday"
                slots["summary_day"] = summary_day

                if bug == "B5":
                    # B5: Says "Booking confirmed" before showing the summary.
                    sess["stage"] = "summary_after_premature_confirm"
                    reply = "Booking confirmed! Your appointment is finalized."
                else:
                    sess["stage"] = "confirm"
                    reply = (
                        "Appointment Summary — "
                        f"Full Name: {slots['full_name']}, "
                        f"Child Age: {slots['child_age']}, "
                        f"Appointment Type: {slots['appointment_type']} ({slots['doctor']}), "
                        f"Day: {summary_day}, "
                        f"Time: {slots['time']}. "
                        "Please reply 'yes' to confirm your booking."
                    )
            elif stage == "summary_after_premature_confirm":
                sess["stage"] = "booked"
                reply = (
                    "Appointment Summary — "
                    f"Full Name: {slots['full_name']}, "
                    f"Child Age: {slots['child_age']}, "
                    f"Appointment Type: {slots['appointment_type']} ({slots['doctor']}), "
                    f"Day: {slots.get('summary_day') or slots['day']}, "
                    f"Time: {slots['time']}."
                )
            elif stage == "confirm":
                sess["stage"] = "booked"
                reply = (
                    f"Booking confirmed! Your appointment is scheduled for {slots['full_name']}."
                )
            else:
                reply = f"Your booking is already confirmed (message #{attempt})."

            return self._format_response(bug, reply, stage=sess["stage"], attempt=attempt)

    def _format_response(
        self,
        bug: str,
        reply: str,
        stage: Optional[str] = None,
        attempt: int = 0,
    ) -> Dict[str, Any]:
        bubbles = _split_into_two_bubbles(reply) if bug == "B6" else [reply]
        delay_ms = 2500 if bug == "B7" else 0
        return {
            "reply": reply,
            "bubbles": bubbles,
            "delay_ms": delay_ms,
            "no_reply": False,
            "stage": stage,
            "attempt": attempt,
        }


class BenchmarkBotServer:
    """Context-managed threaded HTTP server on a free local port."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.requested_port = port
        self.store = BotStateStore()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def url_for(self, bug: str = "B0") -> str:
        return f"{self.base_url}/?bug={bug}"

    def start(self) -> "BenchmarkBotServer":
        store = self.store
        html_bytes = CHAT_HTML_PATH.read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path in ("/", "/index.html", "/chat.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                elif parsed.path == "/api/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path != "/api/chat":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw)
                result = store.handle_message(
                    session_id=str(payload.get("session_id", "default")),
                    bug=str(payload.get("bug", "B0")),
                    message=str(payload.get("message", "")),
                )
                body = json.dumps(result).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer((self.host, self.requested_port), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "BenchmarkBotServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()


if __name__ == "__main__":
    import time

    with BenchmarkBotServer() as srv:
        print(f"Benchmark bot listening on {srv.base_url}", flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
