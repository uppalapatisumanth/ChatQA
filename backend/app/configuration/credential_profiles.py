"""
Secure Credential Profiles & Secret Handling — Phase 7 (M13).

Provides explicit, domain-agnostic credential profile management for authorized test targets:
  - CredentialProfile: structured, controlled credential container preventing secret leaks
  - CredentialProfileManager: loads profiles from environment, enforces explicit selection
  - sanitize_text: centralized sanitizer redacting passwords, tokens, API keys, and secrets

Zero domain-specific code. Zero hardcoded credentials.
"""
import os
import re
import json
import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

# Known environment variable prefixes and provider keys
CRED_ENV_PREFIX = "CHATQA_CRED_"
PROVIDER_KEYS = [
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "XAI_API_KEY",
    "GOOGLE_API_KEY",
]


class CredentialProfile:
    """
    Controlled credential container for a single authorized account profile.
    Raw secrets are stored in private attributes and are never exposed via
    __repr__, __str__, dict serialization, or LLM prompt formatting.
    """

    def __init__(
        self,
        profile_name: str,
        username: Optional[str] = None,
        password: Optional[str] = None,
        access_token: Optional[str] = None,
        api_token: Optional[str] = None,
        extra_secrets: Optional[Dict[str, str]] = None,
    ):
        self.profile_name = str(profile_name).strip()
        self.username = str(username).strip() if username else None
        self._password: Optional[str] = str(password).strip() if password else None
        self._access_token: Optional[str] = str(access_token).strip() if access_token else None
        self._api_token: Optional[str] = str(api_token).strip() if api_token else None
        self._extra_secrets: Dict[str, str] = dict(extra_secrets or {})

    def is_complete(self) -> bool:
        """
        A profile is complete if it has a username + password, or an access token, or an API token.
        """
        has_user_pass = bool(self.username and self._password)
        has_token = bool(self._access_token or self._api_token)
        return has_user_pass or has_token

    def get_password(self) -> Optional[str]:
        """Controlled getter for browser authentication layer only."""
        return self._password

    def get_access_token(self) -> Optional[str]:
        """Controlled getter for browser authentication layer only."""
        return self._access_token

    def get_api_token(self) -> Optional[str]:
        """Controlled getter for browser authentication layer only."""
        return self._api_token

    def get_secret(self, key: str) -> Optional[str]:
        """Controlled getter for additional custom secrets."""
        return self._extra_secrets.get(key)

    def all_secret_values(self) -> List[str]:
        """
        Returns all non-empty raw secret values so that the sanitizer can redact them.
        """
        secrets: List[str] = []
        if self._password and len(self._password) > 0:
            secrets.append(self._password)
        if self._access_token and len(self._access_token) > 0:
            secrets.append(self._access_token)
        if self._api_token and len(self._api_token) > 0:
            secrets.append(self._api_token)
        for val in self._extra_secrets.values():
            if val and len(str(val)) > 0:
                secrets.append(str(val))
        return secrets

    def to_safe_dict(self) -> Dict[str, Any]:
        """
        Returns a dictionary representation safe for telemetry, logs, and reports.
        Never contains raw secret values.
        """
        return {
            "profile_name": self.profile_name,
            "username": self.username,
            "has_password": bool(self._password),
            "has_access_token": bool(self._access_token),
            "has_api_token": bool(self._api_token),
            "extra_secret_keys": list(self._extra_secrets.keys()),
            "is_complete": self.is_complete(),
        }

    def clear(self) -> None:
        """
        Explicitly wipe secret references from memory to minimize lifetime (Requirement 8).
        """
        self._password = None
        self._access_token = None
        self._api_token = None
        self._extra_secrets.clear()

    def __repr__(self) -> str:
        return (
            f"<CredentialProfile name='{self.profile_name}' "
            f"username='{self.username or 'none'}' "
            f"secrets=[REDACTED]>"
        )

    def __str__(self) -> str:
        return f"CredentialProfile({self.profile_name})"


class CredentialProfileManager:
    """
    Manages loading, validation, and sanitization of credential profiles.
    Loads secrets strictly from environment variables using CHATQA_CRED_<PROFILE>_<FIELD>.
    """

    def __init__(self):
        self._profiles: Dict[str, CredentialProfile] = {}
        self._known_secrets: Set[str] = set()

    def register_profile(self, profile: CredentialProfile) -> None:
        """Register an in-memory profile (e.g. for testing or dynamic configuration)."""
        name_key = profile.profile_name.strip().upper()
        self._profiles[name_key] = profile
        for secret in profile.all_secret_values():
            if secret and len(secret) >= 3:
                self._known_secrets.add(secret)

    def register_secret(self, secret: str) -> None:
        """Register a known secret directly for redaction."""
        if secret and len(secret) >= 3:
            self._known_secrets.add(secret)

    def has_profile(self, profile_name: Optional[str]) -> bool:
        """Check whether a profile exists in memory or environment."""
        if not profile_name:
            return False
        key = profile_name.strip().upper()
        if key in self._profiles:
            return True
        # Check environment
        prefix = f"{CRED_ENV_PREFIX}{key}_"
        return any(k.startswith(prefix) for k in os.environ)

    def load_profile(self, profile_name: Optional[str]) -> Optional[CredentialProfile]:
        """
        Load a credential profile by name.
        Checks registered in-memory profiles first, then inspects environment variables.
        Returns None if profile is unconfigured.
        """
        if not profile_name or not profile_name.strip():
            return None

        key = profile_name.strip().upper()
        if key in self._profiles:
            return self._profiles[key]

        prefix = f"{CRED_ENV_PREFIX}{key}_"
        matching_vars = {k: v for k, v in os.environ.items() if k.startswith(prefix)}

        if not matching_vars:
            return None

        username = matching_vars.get(f"{prefix}USERNAME") or matching_vars.get(f"{prefix}EMAIL")
        password = matching_vars.get(f"{prefix}PASSWORD")
        access_token = matching_vars.get(f"{prefix}ACCESS_TOKEN") or matching_vars.get(f"{prefix}TOKEN")
        api_token = matching_vars.get(f"{prefix}API_TOKEN") or matching_vars.get(f"{prefix}API_KEY")

        # Collect any additional custom secrets
        standard_suffixes = {"USERNAME", "EMAIL", "PASSWORD", "ACCESS_TOKEN", "TOKEN", "API_TOKEN", "API_KEY"}
        extra_secrets: Dict[str, str] = {}
        for env_k, env_v in matching_vars.items():
            suffix = env_k[len(prefix):]
            if suffix not in standard_suffixes and env_v:
                extra_secrets[suffix.lower()] = env_v

        profile = CredentialProfile(
            profile_name=profile_name.strip(),
            username=username,
            password=password,
            access_token=access_token,
            api_token=api_token,
            extra_secrets=extra_secrets,
        )

        self._profiles[key] = profile
        for s in profile.all_secret_values():
            if s and len(s) >= 3:
                self._known_secrets.add(s)

        return profile

    def list_configured_profiles(self) -> List[str]:
        """List all configured profile names from memory and environment."""
        names: Set[str] = set(self._profiles.keys())
        for k in os.environ:
            if k.startswith(CRED_ENV_PREFIX):
                parts = k[len(CRED_ENV_PREFIX):].split("_")
                if parts:
                    names.add(parts[0])
        return sorted(list(names))

    def clear_profile(self, profile_name: str) -> None:
        """Clear a specific profile's secret references and remove from manager."""
        key = profile_name.strip().upper()
        if key in self._profiles:
            self._profiles[key].clear()
            del self._profiles[key]

    def clear_all(self) -> None:
        """Wipe all cached profiles and known secrets from memory."""
        for p in self._profiles.values():
            p.clear()
        self._profiles.clear()
        self._known_secrets.clear()

    def sanitize_text(self, text: str, extra_secrets: Optional[List[Optional[str]]] = None) -> str:
        """
        Redacts any known or provided secrets from error messages, logs, telemetry,
        evidence, and reports. Handles repeated occurrences, JSON structures, and traces.
        """
        if not text:
            return ""

        sanitized = str(text)

        # 1. Collect all target secrets
        secrets_to_redact: Set[str] = set(self._known_secrets)

        # Add provider API keys
        for k in PROVIDER_KEYS:
            val = os.environ.get(k)
            if val and len(val.strip()) >= 3:
                secrets_to_redact.add(val.strip())

        # Add active profile secrets
        for p in self._profiles.values():
            for s in p.all_secret_values():
                if s and len(s) >= 3:
                    secrets_to_redact.add(s)

        # Add extra secrets
        if extra_secrets:
            for s in extra_secrets:
                if s and len(str(s).strip()) >= 3:
                    secrets_to_redact.add(str(s).strip())

        # 2. Exact string substitution (longest first to avoid partial substring artifacts)
        sorted_secrets = sorted(secrets_to_redact, key=len, reverse=True)
        for secret in sorted_secrets:
            sanitized = sanitized.replace(secret, "[REDACTED]")

        # 3. Regex passes for pattern-based secret disclosure
        # Bearer tokens
        sanitized = re.sub(
            r'(Bearer\s+)[a-zA-Z0-9_\-\.]{6,}',
            r'\1[REDACTED]',
            sanitized,
            flags=re.IGNORECASE,
        )

        # JSON key-value pairs e.g. "password": "value" or 'token': 'value'
        json_secret_pattern = re.compile(
            r'(["\'](?:password|token|access_token|api_key|api_token|secret|authorization)["\']\s*:\s*["\'])([^"\']+)(["\'])',
            re.IGNORECASE,
        )
        sanitized = json_secret_pattern.sub(r'\1[REDACTED]\3', sanitized)

        # URL query parameters e.g. ?token=xyz or &key=abc
        url_param_pattern = re.compile(
            r'([?&](?:password|token|key|secret|api_key)=)([^&\s"\'\\)]+)',
            re.IGNORECASE,
        )
        sanitized = url_param_pattern.sub(r'\1[REDACTED]', sanitized)

        # HTTP Basic Auth in URL e.g. http://user:pass@host
        basic_auth_url = re.compile(r'(https?://[^:\s]+:)([^@\s]+)(@)', re.IGNORECASE)
        sanitized = basic_auth_url.sub(r'\1[REDACTED]\3', sanitized)

        return sanitized


# Global default manager instance
_GLOBAL_CREDENTIAL_MANAGER = CredentialProfileManager()


def get_credential_manager() -> CredentialProfileManager:
    """Returns the global default CredentialProfileManager."""
    return _GLOBAL_CREDENTIAL_MANAGER


def sanitize_text(text: str, extra_secrets: Optional[List[Optional[str]]] = None) -> str:
    """Centralized secret sanitizer delegating to CredentialProfileManager."""
    return _GLOBAL_CREDENTIAL_MANAGER.sanitize_text(text, extra_secrets=extra_secrets)
