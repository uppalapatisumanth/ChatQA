"""
Secure Multi-Provider Credentials Module for ChatQA Pro.

Loads environment variables strictly from .env without printing, logging, or exposing
sensitive secrets in diagnostics, logs, or error traces.
Provides a central logging filter, global formatter sanitizer, stream sanitizer,
and exception sanitizer.
"""
import io
import logging
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, List, Optional, Set

logger = logging.getLogger(__name__)

# Known normalized provider keys
PROVIDER_KEYS = [
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "XAI_API_KEY",
    "GOOGLE_API_KEY",
]

# Canonical default Gemini model (reads from environment with default)
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Re-export Phase 7 Credential Profile abstractions
from backend.app.configuration.credential_profiles import (
    CredentialProfile,
    CredentialProfileManager,
    get_credential_manager,
)


def find_project_root() -> Path:
    """Finds project root containing .env or pyproject.toml."""
    current = Path(__file__).resolve().parent
    for _ in range(5):
        if (current / ".env").exists() or (current / "pyproject.toml").exists():
            return current
        if current.parent == current:
            break
        current = current.parent
    return Path.cwd()


def load_project_env(env_path: Optional[Path] = None) -> bool:
    """
    Loads .env file into os.environ securely.
    Never prints or logs credential values.
    """
    try:
        import dotenv
    except ImportError:
        logger.warning("python-dotenv not installed; relying on system environment variables.")
        return False

    target = env_path or (find_project_root() / ".env")
    if target.exists():
        dotenv.load_dotenv(dotenv_path=target, override=False)
        return True
    return False


def get_credential(key_name: str, fallback_keys: Optional[List[str]] = None) -> Optional[str]:
    """
    Retrieves credential from environment.
    Returns stripped string or None if unset or blank.
    """
    val = os.environ.get(key_name)
    if val and val.strip():
        return val.strip()

    if fallback_keys:
        for fb in fallback_keys:
            fb_val = os.environ.get(fb)
            if fb_val and fb_val.strip():
                return fb_val.strip()

    return None


def is_credential_configured(key_name: str, fallback_keys: Optional[List[str]] = None) -> bool:
    """Returns True if credential exists and is non-empty."""
    return get_credential(key_name, fallback_keys) is not None


def mask_credential(secret: Optional[str]) -> str:
    """
    Returns a safe diagnostic representation.
    NEVER prints secret characters, prefixes, or suffixes.
    """
    if not secret or not secret.strip():
        return "[NOT CONFIGURED]"
    return "[CONFIGURED - REDACTED]"


_REGISTERED_SECRETS: Set[str] = set()


def register_secret_for_sanitization(secret: Optional[str]) -> None:
    """Registers a secret string to be redacted across all logging and exceptions."""
    if secret and len(secret.strip()) >= 4:
        _REGISTERED_SECRETS.add(secret.strip())


def get_known_secrets() -> Set[str]:
    """Collects all known configured and registered secrets for redacting."""
    secrets = set(_REGISTERED_SECRETS)
    for k in PROVIDER_KEYS:
        val = os.environ.get(k)
        if val and len(val.strip()) >= 4:
            secrets.add(val.strip())
    return secrets


def sanitize_text(text: str, extra_secrets: Optional[List[Optional[str]]] = None) -> str:
    """
    Redacts any known or provided secrets AND matches secret patterns
    (Google API keys, Bearer tokens, URL key parameters) from error messages, logs, or traces.
    """
    if not text:
        return ""

    sanitized = str(text)

    # 1. Exact string substitution for registered/known secrets
    secrets_to_redact = get_known_secrets()
    if extra_secrets:
        for s in extra_secrets:
            if s and len(s.strip()) >= 4:
                secrets_to_redact.add(s.strip())

    for secret in sorted(secrets_to_redact, key=len, reverse=True):
        sanitized = sanitized.replace(secret, "[REDACTED_API_KEY]")

    # 2. Pattern-based redaction (handles unregistered keys conforming to standard formats)
    # Google API Key pattern: AIza followed by 25-50 characters
    sanitized = re.sub(r'AIza[0-9A-Za-z_\-]{25,50}', '[REDACTED_API_KEY]', sanitized)

    # Bearer tokens in headers or text
    sanitized = re.sub(r'Bearer\s+[a-zA-Z0-9_\-\.]{8,}', 'Bearer [REDACTED_API_KEY]', sanitized)

    # URL query parameter keys e.g. key=... or api_key=...
    sanitized = re.sub(r'(?:api_key|apikey|key)=([a-zA-Z0-9_\-\.]{8,})', r'key=[REDACTED_API_KEY]', sanitized)

    return sanitized


def sanitize_exception_chain(exc: Exception, extra_secrets: Optional[List[Optional[str]]] = None) -> str:
    """
    Recursively formats and sanitizes an exception, its __cause__, and __context__.
    """
    formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return sanitize_text(formatted, extra_secrets=extra_secrets)


class SecretSanitizingLoggingFilter(logging.Filter):
    """
    Central Python logging filter that intercepts all LogRecord objects
    and redacts API keys and secrets from the message, formatted arguments,
    exception info, and stack traces.
    """
    def __init__(self, extra_secrets: Optional[List[str]] = None):
        super().__init__()
        self.extra_secrets = extra_secrets or []
        for s in self.extra_secrets:
            register_secret_for_sanitization(s)

    def filter(self, record: logging.LogRecord) -> bool:
        if record.msg:
            record.msg = sanitize_text(str(record.msg), self.extra_secrets)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    sanitize_text(str(a), self.extra_secrets) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: sanitize_text(str(v), self.extra_secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        if record.exc_text:
            record.exc_text = sanitize_text(record.exc_text, self.extra_secrets)
        if record.stack_info:
            record.stack_info = sanitize_text(record.stack_info, self.extra_secrets)
        return True


_FORMATTER_PATCHED = False
_STREAM_PATCHED = False


class SanitizedStream:
    """Stream wrapper that sanitizes text written to stdout or stderr."""
    def __init__(self, underlying_stream):
        self.underlying_stream = underlying_stream

    def write(self, s: str) -> int:
        return self.underlying_stream.write(sanitize_text(s))

    def flush(self) -> None:
        return self.underlying_stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.underlying_stream, name)


def install_central_logging_sanitizer(extra_secrets: Optional[List[str]] = None) -> SecretSanitizingLoggingFilter:
    """
    Attaches the SecretSanitizingLoggingFilter to the root logger and all active handlers,
    installs global Formatter sanitization, and sets up uncaught exception hook.
    """
    global _FORMATTER_PATCHED, _STREAM_PATCHED
    if extra_secrets:
        for s in extra_secrets:
            register_secret_for_sanitization(s)

    filt = SecretSanitizingLoggingFilter(extra_secrets=extra_secrets)
    root = logging.getLogger()
    root.addFilter(filt)
    for handler in root.handlers:
        handler.addFilter(filt)

    if not _FORMATTER_PATCHED:
        orig_format = logging.Formatter.format

        def sanitized_format(self, record):
            formatted = orig_format(self, record)
            return sanitize_text(formatted)

        logging.Formatter.format = sanitized_format
        _FORMATTER_PATCHED = True

    # Uncaught exception hook wrapper
    orig_excepthook = sys.excepthook

    def sanitized_excepthook(exc_type, exc_value, exc_tb):
        formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        sys.stderr.write(sanitize_text(formatted))

    sys.excepthook = sanitized_excepthook

    return filt
