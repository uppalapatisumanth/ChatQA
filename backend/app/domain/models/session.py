"""
Session Isolation Domain Models — Phase 5 (M13) & Round 11 (Safe CDP Browser Attachment).

Defines browser session isolation and attachment primitives:
  - AuthMode: ISOLATED_ANONYMOUS / ISOLATED_AUTHENTICATED
  - BrowserMode: ISOLATED / CDP_ATTACHED
  - SessionConfig: per-scenario context configuration
  - SessionContext: runtime tracking of an isolated or attached browser context
  - SessionTeardownResult: evidence of cleanup outcome

All models are domain-agnostic. No target-specific logic.
"""
import uuid
import datetime
from enum import Enum
from typing import Any, Dict, Optional
from urllib.parse import urlparse, urlunparse
from pydantic import BaseModel, Field, model_validator


class AuthMode(str, Enum):
    """Authentication mode for browser session isolation."""
    ISOLATED_ANONYMOUS = "ISOLATED_ANONYMOUS"
    ISOLATED_AUTHENTICATED = "ISOLATED_AUTHENTICATED"


class BrowserMode(str, Enum):
    """Browser lifecycle and ownership mode."""
    ISOLATED = "ISOLATED"
    CDP_ATTACHED = "CDP_ATTACHED"


def validate_cdp_endpoint_url(cdp_url: Optional[str]) -> str:
    """
    Validate a Chrome DevTools Protocol (CDP) endpoint URL.
    Raises ValueError if empty or malformed.
    """
    if not cdp_url or not isinstance(cdp_url, str) or not cdp_url.strip():
        raise ValueError(
            "BrowserMode.CDP_ATTACHED requires a non-empty cdp_url "
            "(e.g. 'http://127.0.0.1:9222')."
        )
    cleaned = cdp_url.strip()
    try:
        parsed = urlparse(cleaned)
    except Exception as exc:
        raise ValueError(f"Invalid cdp_url format: {exc}") from exc

    if parsed.scheme.lower() not in ("http", "https", "ws", "wss"):
        raise ValueError(
            f"Invalid cdp_url scheme '{parsed.scheme}'. "
            "Expected one of: http, https, ws, wss."
        )
    if not parsed.hostname:
        raise ValueError("Invalid cdp_url: missing hostname.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid cdp_url port: {exc}") from exc
    return cleaned


def sanitize_cdp_endpoint_url(cdp_url: Optional[str]) -> str:
    """
    Sanitize a CDP endpoint URL for safe logging without exposing credentials,
    tokens, or query parameters.
    """
    if not cdp_url or not isinstance(cdp_url, str):
        return ""
    try:
        parsed = urlparse(cdp_url.strip())
        if not parsed.scheme or not parsed.hostname:
            return "<redacted-cdp-endpoint>"
        netloc = parsed.hostname
        try:
            if parsed.port:
                netloc = f"{netloc}:{parsed.port}"
        except ValueError:
            pass
        if parsed.username or parsed.password:
            netloc = f"***@{netloc}"
        # Redact websocket devtools token paths / query params in logs
        path = parsed.path or ""
        if "/devtools/" in path:
            prefix = path.split("/devtools/")[0]
            path = f"{prefix}/devtools/<redacted>"
        return urlunparse((parsed.scheme, netloc, path, "", "", ""))
    except Exception:
        return "<redacted-cdp-endpoint>"


class SessionConfig(BaseModel):
    """
    Configuration for a browser session context.
    Passed to PlaywrightAdapter.create_context() to control isolation or attachment behavior.
    """
    auth_mode: AuthMode = Field(
        default=AuthMode.ISOLATED_ANONYMOUS,
        description="Authentication mode: anonymous (default) or authenticated (opt-in).",
    )
    browser_mode: BrowserMode = Field(
        default=BrowserMode.ISOLATED,
        description="Browser mode: ISOLATED (launch clean browser) or CDP_ATTACHED (attach to existing Chrome).",
    )
    cdp_url: Optional[str] = Field(
        default=None,
        description="CDP endpoint URL when browser_mode is CDP_ATTACHED (e.g. 'http://127.0.0.1:9222').",
    )
    viewport_width: int = Field(default=1280, ge=320, le=3840)
    viewport_height: int = Field(default=720, ge=240, le=2160)
    locale: Optional[str] = Field(default=None, description="Browser locale override, e.g. 'en-US'")
    timezone_id: Optional[str] = Field(default=None, description="Timezone ID override, e.g. 'America/New_York'")
    ignore_https_errors: bool = Field(default=False)
    extra_http_headers: Dict[str, str] = Field(default_factory=dict)
    java_script_enabled: bool = Field(default=True)
    user_agent: Optional[str] = Field(default=None)
    credential_profile_name: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def _validate_cdp_configuration(self) -> "SessionConfig":
        if self.browser_mode == BrowserMode.CDP_ATTACHED:
            self.cdp_url = validate_cdp_endpoint_url(self.cdp_url)
        elif self.cdp_url is not None and self.cdp_url.strip():
            self.cdp_url = validate_cdp_endpoint_url(self.cdp_url)
        return self

    def get_sanitized_cdp_url(self) -> str:
        """Return a log-safe representation of cdp_url without secrets or tokens."""
        return sanitize_cdp_endpoint_url(self.cdp_url)


class SessionContext(BaseModel):
    """
    Runtime representation of an active browser session.
    Created by PlaywrightAdapter.create_context(), destroyed or detached by close_context().
    """
    session_id: str = Field(
        default_factory=lambda: f"ses-{uuid.uuid4().hex[:12]}",
        description="Unique session identifier (never reused across scenarios).",
    )
    execution_id: str = Field(
        default="",
        description="Parent execution ID tying this session to a scenario run.",
    )
    scenario_id: str = Field(
        default="",
        description="Scenario that owns this session.",
    )
    browser_context_id: str = Field(
        default_factory=lambda: f"ctx-{uuid.uuid4().hex[:12]}",
        description="Playwright BrowserContext identifier.",
    )
    auth_mode: AuthMode = Field(default=AuthMode.ISOLATED_ANONYMOUS)
    browser_mode: BrowserMode = Field(default=BrowserMode.ISOLATED)
    credential_profile_name: Optional[str] = Field(default=None)
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    closed_at: Optional[str] = Field(default=None)
    is_active: bool = Field(default=True)
    cleanup_success: bool = Field(default=False)
    cleanup_error: Optional[str] = Field(default=None)

    def mark_closed(self, success: bool = True, error: Optional[str] = None) -> None:
        """Record closure of this session context."""
        self.closed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.is_active = False
        self.cleanup_success = success
        self.cleanup_error = error


class SessionTeardownResult(BaseModel):
    """Evidence record of session teardown outcome."""
    session_id: str
    browser_context_id: str
    success: bool
    error: Optional[str] = None
    cookies_cleared: bool = True
    storage_cleared: bool = True
    service_workers_cleared: bool = True
    external_browser_preserved: bool = False
    teardown_duration_ms: float = 0.0
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
