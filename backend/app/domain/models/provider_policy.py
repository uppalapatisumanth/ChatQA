"""
Provider Execution Policy Domain Models — ChatQA Phase 9B.

Defines run-level execution modes, provider failure classifications,
per-call and run-level provenance records, and classification helpers.

SECURITY CONTRACT:
- This module never prints, logs, or stores raw API keys.
- sanitize_text() is called before any error string is stored.

NOT CHANGED by this module:
- Semantic contracts (CompactAgentAction, SemanticChatbotRequest)
- ValueResolver
- Playwright actions
- Transport freshness/recovery
- Response stabilization
"""
import datetime
import re
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, PrivateAttr

import os

# Canonical default Gemini model (reads from environment with default)
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


# ---------------------------------------------------------------------------
# Run-Level Execution Mode
# ---------------------------------------------------------------------------

class ExecutionMode(str, Enum):
    """
    Run-level execution mode.  Decided ONCE for the entire run — never changes
    back from LOCAL_FALLBACK to GEMINI_CERTIFIED within the same run.
    """
    GEMINI_CERTIFIED = "GEMINI_CERTIFIED"
    LOCAL_FALLBACK = "LOCAL_FALLBACK"


# ---------------------------------------------------------------------------
# Provider Failure Classification
# ---------------------------------------------------------------------------

class ProviderFailureClass(str, Enum):
    """
    Canonical classification of provider-side failures.
    Used in stop-reason vocabulary, telemetry, and fallback routing decisions.
    """
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    """HTTP 500/503/504, network timeout, transient connection failure."""

    PROVIDER_QUOTA_EXHAUSTED = "PROVIDER_QUOTA_EXHAUSTED"
    """
    HTTP 429 with daily/project quota exhaustion signal.
    DO NOT retry.  Switch to LOCAL_FALLBACK or BLOCKED immediately.
    """

    PROVIDER_MISCONFIGURED = "PROVIDER_MISCONFIGURED"
    """
    HTTP 400/401/403/404, invalid model, invalid API key, schema config errors.
    DO NOT retry.
    """

    PROVIDER_INVALID_RESPONSE = "PROVIDER_INVALID_RESPONSE"
    """
    Request accepted, response arrived, but response is malformed / fails schema.
    May be retried within the per-call total cap.
    Nothing may be sent to the chatbot from an invalid response.
    """

    PROVIDER_PROVENANCE_MISMATCH = "PROVIDER_PROVENANCE_MISMATCH"
    """
    Provider or model at runtime does not match the expected execution_mode contract.
    Run fails loudly.  Result is not certified.
    """


# ---------------------------------------------------------------------------
# Classification Helpers
# ---------------------------------------------------------------------------

def provider_failure_to_stop_condition(failure_class: ProviderFailureClass) -> Any:
    """
    Deterministically maps a ProviderFailureClass to its matching canonical StopCondition.
    """
    from backend.app.domain.models.agent_state import StopCondition

    mapping = {
        ProviderFailureClass.PROVIDER_UNAVAILABLE: StopCondition.PROVIDER_UNAVAILABLE,
        ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED: StopCondition.PROVIDER_QUOTA_EXHAUSTED,
        ProviderFailureClass.PROVIDER_MISCONFIGURED: StopCondition.PROVIDER_MISCONFIGURED,
        ProviderFailureClass.PROVIDER_INVALID_RESPONSE: StopCondition.PROVIDER_INVALID_RESPONSE,
        ProviderFailureClass.PROVIDER_PROVENANCE_MISMATCH: StopCondition.PROVIDER_PROVENANCE_MISMATCH,
    }
    return mapping.get(failure_class, StopCondition.PROVIDER_UNAVAILABLE)


def is_daily_quota_429(error_text: str) -> bool:
    """
    Returns True when an error text contains signals of a DAILY/PROJECT quota
    exhaustion (not a per-minute rate-limit).

    Detects: PerDay, per_day, per-day, daily, PerProject, project quota,
    RESOURCE_EXHAUSTED with per-day signals.
    """
    t = error_text.lower()

    # 1. Explicit daily/project quota IDs and metrics are authoritative
    explicit_daily_signals = [
        "generaterequestsperday",
        "perday",
        "per_day",
        "per-day",
        "perproject",
        "per_project",
        "per-project",
        "project quota",
        "day quota",
        "daily quota",
    ]
    if any(s in t for s in explicit_daily_signals):
        # Even if Google returns a transient retryDelay in RetryInfo,
        # GenerateRequestsPerDayPerProjectPerModel-FreeTier is an unrecoverable daily ceiling.
        return True

    # 2. A short retry delay (<= 65s) indicates a pure per-minute rate-limit window
    delay = extract_retry_delay_seconds(error_text)
    if delay is not None and delay <= 65.0:
        return False

    if any(m in t for m in ["perminute", "per_minute", "per-minute", "requests per minute", "minute limit"]):
        return False

    daily_signals = [
        "daily",
        "resource_exhausted",
    ]
    has_resource_exhausted = "resource_exhausted" in t
    has_daily = "daily" in t

    if has_daily:
        return True
    if has_resource_exhausted and any(s in t for s in ["perday", "per_day", "per-day", "daily"]):
        return True
    return False


def extract_retry_delay_seconds(error_text: str) -> Optional[float]:
    """
    Parses a provider-supplied retry-delay hint from an error message.
    Returns seconds as float, or None if not found.
    """
    t = error_text.lower()
    # milliseconds: "retry in 1500 ms" / "retry_delay: 1500ms"
    m_ms = re.search(r"retry(?:[_\s-]+(?:in|delay|after))?[\s:=]*(\d+(?:\.\d+)?)\s*ms\b", t)
    if m_ms:
        try:
            return max(1.0, float(m_ms.group(1)) / 1000.0)
        except ValueError:
            pass
    # seconds: "retry in 30s" / "retryDelay: 30"
    m_s = re.search(r"retry(?:[_\s-]+(?:in|delay|after))?[\s:=]*(\d+(?:\.\d+)?)\s*s?\b", t)
    if m_s:
        try:
            return max(1.0, float(m_s.group(1)))
        except ValueError:
            pass
    return None


def _extract_http_status(error: Exception) -> Optional[int]:
    """
    Tries to extract an HTTP status code from a provider exception.
    Checks: .status_code attribute, .code attribute, or numeric string in message.
    """
    for attr in ("status_code", "code", "http_status", "status"):
        val = getattr(error, attr, None)
        if val is not None:
            try:
                code = int(val)
                if 100 <= code < 600:
                    return code
            except (TypeError, ValueError):
                pass
    # Scan message string for "HTTP 4xx/5xx" or bare status codes
    err_str = str(error)
    m = re.search(r"\b(4\d{2}|5\d{2})\b", err_str)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return None


def classify_provider_failure(
    error: Exception,
    http_status: Optional[int] = None,
) -> ProviderFailureClass:
    """
    Classifies a provider exception into a ProviderFailureClass.

    Priority order:
      1. Explicit http_status argument (caller-supplied)
      2. http_status extracted from exception attributes
      3. String-based heuristics

    IMPORTANT DISTINCTION (from spec Section 3):
      - REQUEST rejected by provider → PROVIDER_MISCONFIGURED
      - REQUEST accepted, RESPONSE malformed → PROVIDER_INVALID_RESPONSE
    """
    # Step 1: resolve HTTP status
    status = http_status
    if status is None:
        status = _extract_http_status(error)

    # Step 2: HTTP-status-first classification
    if status is not None:
        if status in (400, 401, 403, 404):
            return ProviderFailureClass.PROVIDER_MISCONFIGURED
        if status == 429:
            if is_daily_quota_429(str(error)):
                return ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED
            # Transient 429 — treated as PROVIDER_UNAVAILABLE for retry purposes
            return ProviderFailureClass.PROVIDER_UNAVAILABLE
        if status in (500, 503, 504):
            return ProviderFailureClass.PROVIDER_UNAVAILABLE
        # Any other 4xx: treat as PROVIDER_MISCONFIGURED
        if 400 <= status < 500:
            return ProviderFailureClass.PROVIDER_MISCONFIGURED
        # Any other 5xx: treat as PROVIDER_UNAVAILABLE
        if 500 <= status < 600:
            return ProviderFailureClass.PROVIDER_UNAVAILABLE

    # Step 3: string-based heuristics
    err_str = str(error).lower()

    # Misconfigured signals (request rejected)
    misconfigured_signals = [
        "401", "403", "404",
        "unauthorized", "forbidden",
        "api key not configured",
        "invalid api key", "invalid_api_key",
        "misconfigured",
        "not found",
        "invalid model",
        "model not found",
        "bad request",
        "invalid_argument",
    ]
    if any(s in err_str for s in misconfigured_signals):
        return ProviderFailureClass.PROVIDER_MISCONFIGURED

    # Quota exhausted (daily/project)
    if is_daily_quota_429(str(error)):
        return ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED

    # Transient 429 / rate limit (not daily)
    if "429" in err_str or "rate limit" in err_str or "rate_limit" in err_str:
        return ProviderFailureClass.PROVIDER_UNAVAILABLE

    # Timeout
    if isinstance(error, (TimeoutError,)) or any(s in err_str for s in ["timed out", "timeout"]):
        return ProviderFailureClass.PROVIDER_UNAVAILABLE

    # Network/server unavailable
    unavailable_signals = [
        "500", "503", "504",
        "connection", "econnrefused", "dns",
        "network", "unavailable", "service unavailable",
        "failed to connect",
    ]
    if any(s in err_str for s in unavailable_signals):
        return ProviderFailureClass.PROVIDER_UNAVAILABLE

    # Invalid response (request accepted, response malformed)
    invalid_response_signals = [
        "json", "parse", "invalid json",
        "validation", "schema", "malformed",
        "invalid response", "parse error",
        "pydantic", "model_validate",
    ]
    if any(s in err_str for s in invalid_response_signals):
        return ProviderFailureClass.PROVIDER_INVALID_RESPONSE

    # Default: unavailable (retryable)
    return ProviderFailureClass.PROVIDER_UNAVAILABLE


# ---------------------------------------------------------------------------
# Per-Call Telemetry Record
# ---------------------------------------------------------------------------

class ProviderCallRecord(BaseModel):
    """
    Telemetry record for a single logical provider invocation
    (may include retries within the total cap).
    """
    provider: str
    model: str
    role: str = ""
    task: str = ""
    execution_mode: ExecutionMode = ExecutionMode.GEMINI_CERTIFIED
    attempt_number: int = 1
    max_attempts: int = 1
    success: bool = False
    failure_class: Optional[ProviderFailureClass] = None
    error_sanitized: Optional[str] = None
    latency_ms: float = 0.0
    wait_ms: float = 0.0
    api_ms: float = 0.0
    total_elapsed_ms: float = 0.0
    per_attempt_timeout_s: Optional[float] = None
    total_cap_s: Optional[float] = None
    timed_out: bool = False
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    http_status: Optional[int] = None
    quota_metric: Optional[str] = None
    retry_delay_hint_s: Optional[float] = None
    _already_counted: bool = PrivateAttr(default=False)


# ---------------------------------------------------------------------------
# Health Gate Result
# ---------------------------------------------------------------------------

class HealthGateResult(BaseModel):
    """Result of the pre-run Gemini health gate."""
    passed: bool
    provider: str
    model: str
    latency_ms: float = 0.0
    failure_class: Optional[ProviderFailureClass] = None
    error_sanitized: Optional[str] = None
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    # One generateContent call was made (contract verification)
    structured_contract_verified: bool = False


# ---------------------------------------------------------------------------
# Run-Level Provider Provenance
# ---------------------------------------------------------------------------

class RunProviderProvenance(BaseModel):
    """
    Aggregate provenance record for the entire run.
    Recorded at run completion in the final report and AgentExecutionResult.
    """
    configured_provider: str = ""
    configured_model: str = ""
    execution_mode: ExecutionMode = ExecutionMode.GEMINI_CERTIFIED
    fallback_enabled: bool = False
    fallback_occurred: bool = False
    fallback_reason: Optional[str] = None
    fallback_at_step: Optional[int] = None
    health_gate_passed: Optional[bool] = None
    health_gate_latency_ms: Optional[float] = None
    health_gate_failure_class: Optional[ProviderFailureClass] = None

    # Aggregate latency
    total_provider_latency_ms: float = 0.0
    total_llm_latency_ms: float = 0.0
    average_llm_latency_ms: float = 0.0
    max_llm_latency_ms: float = 0.0

    # Request counts
    gemini_request_count: int = 0
    ollama_request_count: int = 0
    total_provider_calls: int = 0
    total_retries: int = 0
    total_fallbacks: int = 0
    quota_exhaustion_events: int = 0

    # Per-step latency list (for median computation by callers)
    per_step_latency_ms: List[float] = Field(default_factory=list)

    # Full call records
    call_records: List[ProviderCallRecord] = Field(default_factory=list)

    # Certification / Verification
    provider_verified: bool = True
    certification_note: str = ""

    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )

    def __init__(self, **data: Any):
        if "is_certified" in data and "provider_verified" not in data:
            data["provider_verified"] = data.pop("is_certified")
        super().__init__(**data)

    @property
    def is_certified(self) -> bool:
        return self.provider_verified

    @is_certified.setter
    def is_certified(self, value: bool) -> None:
        self.provider_verified = value

