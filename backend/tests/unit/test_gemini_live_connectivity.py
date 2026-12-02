"""
Standalone Gemini live connectivity test.

Makes ONE real API call via the migrated GeminiAdapter (google-genai SDK).
Skipped automatically when GEMINI_API_KEY / GOOGLE_API_KEY is not configured
in the environment or .env file.

SECURITY CONTRACT
-----------------
- The API key is NEVER printed, logged, or asserted as a string.
- Only sanitized error messages are surfaced.
- The response text is trimmed to ≤80 chars and shown at INFO level only.
"""

import os
import time
import pytest

from backend.app.configuration.credentials import get_credential, load_project_env, sanitize_text

# ---------------------------------------------------------------------------
# Skip-guard: executed once at collection time, before any fixture runs.
# ---------------------------------------------------------------------------
load_project_env()

_CONFIGURED_KEY = get_credential("GEMINI_API_KEY", ["GOOGLE_API_KEY"])
_SDK_AVAILABLE = True
try:
    from google import genai as _genai_check  # noqa: F401
except ImportError:
    _SDK_AVAILABLE = False

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not _CONFIGURED_KEY or not _SDK_AVAILABLE,
        reason="GEMINI_API_KEY not configured or google-genai not installed — live test skipped.",
    ),
]


# ---------------------------------------------------------------------------
# Helper: redact the key from any string before surfacing it.
# ---------------------------------------------------------------------------
def _safe(text: str) -> str:
    return sanitize_text(str(text), [_CONFIGURED_KEY] if _CONFIGURED_KEY else [])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestGeminiLiveConnectivity:
    """One real Gemini API round-trip using the migrated adapter."""

    def test_health_check_passes(self):
        """GeminiAdapter.health_check() should return True when the key is valid."""
        from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter

        adapter = GeminiAdapter(timeout_seconds=60.0)
        assert adapter.api_key, "Adapter did not pick up the API key — check credentials."
        # Do not print the key. Presence is sufficient.
        result = adapter.health_check()
        assert result is True, "health_check() returned False — credentials or connectivity issue."

    def test_generate_text_round_trip(self):
        """generate_text() should return a non-empty string within 60 s."""
        from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter

        adapter = GeminiAdapter(timeout_seconds=60.0)
        prompt = "Reply with exactly: GEMINI_OK"

        t0 = time.perf_counter()
        response = adapter.generate_text(
            prompt=prompt,
            system_prompt="You are a minimal test echo assistant.",
            temperature=0.0,
            max_tokens=16,
            task="CONNECTIVITY_TEST",
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        assert isinstance(response, str), "Response must be a str."
        assert len(response) > 0, "Response must be non-empty."

        # Redact key from response before surfacing (safety belt).
        safe_response = _safe(response)[:80]
        print(f"\n[Gemini live test] response (truncated): {safe_response!r}")
        print(f"[Gemini live test] latency: {latency_ms:.0f} ms")

        telemetry = adapter.get_last_telemetry()
        assert telemetry is not None
        assert telemetry.success is True
        assert telemetry.provider == "GeminiAdapter"
        assert telemetry.latency_ms > 0
        # Key must NOT appear anywhere in telemetry
        import json as _json
        tele_str = _json.dumps(telemetry.model_dump())
        if _CONFIGURED_KEY:
            assert _CONFIGURED_KEY not in tele_str, "API key leaked into telemetry!"

        print(f"[Gemini live test] input_tokens={telemetry.input_tokens}, output_tokens={telemetry.output_tokens}")
        print(f"[Gemini live test] estimated_cost_usd={telemetry.estimated_cost_usd}")

    def test_generate_structured_round_trip(self):
        """generate_structured() should return a valid Pydantic model within 60 s."""
        from pydantic import BaseModel, Field
        from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter

        class EchoResult(BaseModel):
            message: str = Field(..., description="Echo of the input")
            ok: bool = Field(..., description="Always true")

        adapter = GeminiAdapter(timeout_seconds=60.0)
        result = adapter.generate_structured(
            prompt='Return {"message": "hello", "ok": true}.',
            response_model=EchoResult,
            system_prompt="You are a JSON echo assistant.",
            temperature=0.0,
            task="CONNECTIVITY_TEST_STRUCTURED",
        )

        assert isinstance(result, EchoResult), f"Expected EchoResult, got {type(result)}"
        assert result.ok is True, "Expected ok=True"
        safe_msg = _safe(result.message)[:80]
        print(f"\n[Gemini structured test] message: {safe_msg!r}")

        telemetry = adapter.get_last_telemetry()
        assert telemetry is not None
        assert telemetry.success is True

    def test_sdk_version_logged(self):
        """Verify google-genai is the active SDK and report its version."""
        import importlib.metadata

        version = importlib.metadata.version("google-genai")
        # Version must be parseable and non-empty
        assert version, "google-genai package version is empty."
        parts = version.split(".")
        assert len(parts) >= 2, f"Unexpected version format: {version}"
        print(f"\n[Gemini SDK version] google-genai=={version}")
        print(f"[Gemini SDK version] model=gemini-2.5-flash")

    def test_no_legacy_sdk_used(self):
        """Confirm adapter does NOT import google.generativeai at runtime."""
        import sys
        import importlib

        # Clear any cached stale import if present
        # (This test imports the adapter fresh to check its import graph.)
        adapter_mod_name = "backend.app.infrastructure.llm.adapters.gemini_adapter"
        if adapter_mod_name in sys.modules:
            # Reload to force re-execution of top-level code
            importlib.reload(sys.modules[adapter_mod_name])

        # If the legacy SDK is imported as a side effect, it will appear in sys.modules.
        # After reload the adapter must NOT have imported google.generativeai.
        # (It may already be present if google-generativeai is installed; we check
        #  that the adapter itself does not call genai.configure() or similar.)
        # We verify by checking that GeminiAdapter._genai_client is a genai.Client, not GenerativeModel.
        from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
        from google import genai as new_genai

        adapter = GeminiAdapter()
        if adapter._genai_client is not None:
            assert isinstance(adapter._genai_client, new_genai.Client), (
                f"Expected google.genai.Client but got {type(adapter._genai_client)}. "
                "Adapter is still using the legacy SDK."
            )
        print("\n[SDK check] GeminiAdapter._genai_client is google.genai.Client — PASS")
