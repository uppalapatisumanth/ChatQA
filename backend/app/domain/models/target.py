"""
External Target Domain Models — Milestone 13 Phase 8.

Domain-agnostic target specification, configuration validation, and safe serialization.
Zero customer/vendor/domain-specific logic.
"""
import re
import urllib.parse
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.configuration.credential_profiles import (
    CredentialProfileManager,
    get_credential_manager,
    sanitize_text as sanitize_credential_text,
)
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RequirementSpecification,
    RiskLevel,
    TestStrategy,
)
from backend.app.domain.models.session import (
    AuthMode,
    BrowserMode,
    sanitize_cdp_endpoint_url,
    validate_cdp_endpoint_url,
)


class GuidanceTraceType(str, Enum):
    """
    Distinguishes guidance origins for complete autonomy proof.
    Ensures ChatQA does not claim autonomous discovery for user-guided routes.
    """
    GUIDANCE_SUPPLIED = "GUIDANCE_SUPPLIED"
    AUTONOMOUS_OBSERVATION = "AUTONOMOUS_OBSERVATION"
    AUTONOMOUS_ACTION = "AUTONOMOUS_ACTION"


class TargetConfigurationError(ValueError):
    """Raised when external target configuration is malformed or violates safety rules."""
    def __init__(self, message: str, errors: Optional[List[str]] = None):
        super().__init__(message)
        self.errors = errors or [message]


# ---------------------------------------------------------------------------
# Global Budget Safety Bounds
# ---------------------------------------------------------------------------
MAX_SCENARIO_TIMEOUT = 1800.0   # 30 minutes
MIN_SCENARIO_TIMEOUT = 5.0      # 5 seconds
MAX_STEP_TIMEOUT = 300.0        # 5 minutes
MIN_STEP_TIMEOUT = 1.0          # 1 second
MAX_BROWSER_ACTION_TIMEOUT = 60.0
MIN_BROWSER_ACTION_TIMEOUT = 0.5
MAX_LLM_TIMEOUT = 120.0
MIN_LLM_TIMEOUT = 1.0
MAX_RETRIES = 5
MIN_RETRIES = 0


# ---------------------------------------------------------------------------
# Navigation Guidance Pattern Validation (Enforces WHAT vs HOW)
# ---------------------------------------------------------------------------
_FORBIDDEN_GUIDANCE_PATTERNS = [
    re.compile(r"#[\w\-]+(?:\[|\b)", re.IGNORECASE),             # CSS IDs (#chat-button)
    re.compile(r"\.[\w\-]+(?:\[|\b)", re.IGNORECASE),             # CSS classes (.submit-btn)
    re.compile(r"//[\w\*]+", re.IGNORECASE),                      # XPath (//div[@id='chat'])
    re.compile(r"xpath=", re.IGNORECASE),
    re.compile(r"css=", re.IGNORECASE),
    re.compile(r"click\s*the\s*selector", re.IGNORECASE),
    re.compile(r"fill\s*the\s*input\s*field", re.IGNORECASE),
]

_SENSITIVE_KEY_PATTERNS = [
    re.compile(r"^(.*_)?password$", re.IGNORECASE),
    re.compile(r"^(.*_)?secret$", re.IGNORECASE),
    re.compile(r"^(.*_)?api_?key$", re.IGNORECASE),
    re.compile(r"^(.*_)?access_?token$", re.IGNORECASE),
    re.compile(r"^(.*_)?auth_?token$", re.IGNORECASE),
    re.compile(r"^(.*_)?bearer_?token$", re.IGNORECASE),
    re.compile(r"^(.*_)?private_?key$", re.IGNORECASE),
]


def sanitize_url(url: str) -> str:
    """
    Sanitizes embedded Basic Auth userinfo and sensitive query params from a URL.
    Example: https://admin:secret123@staging.com/chat -> https://admin:***@staging.com/chat
    """
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url)
        netloc = parsed.netloc
        if "@" in netloc:
            userinfo, hostport = netloc.rsplit("@", 1)
            if ":" in userinfo:
                user, _ = userinfo.split(":", 1)
                sanitized_netloc = f"{user}:***@{hostport}"
            else:
                sanitized_netloc = f"***@{hostport}"
            parsed = parsed._replace(netloc=sanitized_netloc)

        # Sanitize sensitive query parameters
        if parsed.query:
            qs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
            sanitized_qs = []
            for k, v in qs:
                k_lower = k.lower()
                if any(p.search(k_lower) for p in _SENSITIVE_KEY_PATTERNS) or "token" in k_lower or "key" in k_lower or "secret" in k_lower or "auth" in k_lower or "pass" in k_lower:
                    sanitized_qs.append((k, "***REDACTED***"))
                else:
                    sanitized_qs.append((k, sanitize_credential_text(v)))
            parsed = parsed._replace(query=urllib.parse.urlencode(sanitized_qs, safe="*"))

        res = urllib.parse.urlunsplit(parsed)
        return sanitize_credential_text(res)
    except Exception:
        return sanitize_credential_text(url)


class ExternalTargetSpecification(BaseModel):
    """
    Generic, domain-agnostic specification for testing external or staging chatbot targets.

    Customer provides:
      - target_url: endpoint to test (HTTPS / HTTP localhost)
      - target_name: optional safe human-friendly label
      - requirements: business rules and requirements that define expected behavior
      - policies: compliance and safety policies
      - test_data: optional mock facts/fixtures
      - auth_mode: ISOLATED_ANONYMOUS (default) or ISOLATED_AUTHENTICATED
      - credential_profile: explicit named profile (e.g. 'STAGING_USER'), NEVER raw credentials
      - navigation_guidance: optional high-level path intent (WHAT, not HOW)
      - execution_budget: optional budget overrides obeying global bounds
      - metadata: safe non-secret target metadata
    """
    target_url: str = Field(description="Canonical URL of target chatbot/page")
    target_name: Optional[str] = Field(default=None, description="Optional safe human-readable target label")
    requirements: List[str] = Field(default_factory=list, description="Plain-language requirements acting as oracle contract")
    policies: List[str] = Field(default_factory=list, description="Security and behavioral policies")
    test_data: Dict[str, Any] = Field(default_factory=dict, description="Test fixtures/knowledge available to persona")
    auth_mode: AuthMode = Field(default=AuthMode.ISOLATED_ANONYMOUS, description="Session authentication mode")
    browser_mode: BrowserMode = Field(default=BrowserMode.ISOLATED, description="Browser lifecycle mode (ISOLATED or CDP_ATTACHED)")
    cdp_url: Optional[str] = Field(default=None, description="CDP endpoint URL when browser_mode is CDP_ATTACHED")
    credential_profile: Optional[str] = Field(default=None, description="Named credential profile reference only")
    navigation_guidance: Optional[str] = Field(default=None, description="High-level navigation guidance (WHAT route to take)")
    execution_budget: Optional[ExecutionBudgetConfig] = Field(default=None, description="Optional execution budget overrides")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Safe target metadata (environment, version, etc.)")

    def __init__(self, **data: Any):
        try:
            super().__init__(**data)
        except Exception as exc:
            if isinstance(exc, TargetConfigurationError):
                raise exc
            raise TargetConfigurationError(str(exc)) from exc

    @field_validator("auth_mode", mode="before")
    @classmethod
    def _validate_auth_mode(cls, v: Any) -> AuthMode:
        if isinstance(v, AuthMode):
            return v
        if isinstance(v, str):
            v_upper = v.upper().strip()
            if v_upper in AuthMode.__members__:
                return AuthMode[v_upper]
            for mode in AuthMode:
                if mode.value == v_upper:
                    return mode
        raise ValueError(f"Invalid auth_mode '{v}'. Must be 'ISOLATED_ANONYMOUS' or 'ISOLATED_AUTHENTICATED'.")

    @field_validator("browser_mode", mode="before")
    @classmethod
    def _validate_browser_mode(cls, v: Any) -> BrowserMode:
        if isinstance(v, BrowserMode):
            return v
        if isinstance(v, str):
            v_upper = v.upper().strip()
            if v_upper in BrowserMode.__members__:
                return BrowserMode[v_upper]
            for mode in BrowserMode:
                if mode.value == v_upper:
                    return mode
        raise ValueError(f"Invalid browser_mode '{v}'. Must be 'ISOLATED' or 'CDP_ATTACHED'.")

    @model_validator(mode="after")
    def _validate_spec_integrity(self) -> "ExternalTargetSpecification":
        errors: List[str] = []

        # 1. URL validation
        url = (self.target_url or "").strip()
        if not url:
            errors.append("Target URL is missing or empty.")
        else:
            try:
                parsed = urllib.parse.urlsplit(url)
                if parsed.scheme.lower() not in ("http", "https"):
                    errors.append(f"Invalid URL scheme '{parsed.scheme}'. Must be 'http' or 'https'.")
                if not parsed.netloc:
                    errors.append("Target URL must contain a valid host / network location.")
            except Exception as e:
                errors.append(f"Invalid URL structure: {e}")

        # 2. Raw credentials boundary: raw passwords/secrets cannot exist in spec fields
        def _check_sensitive_dict(d: Dict[str, Any], path: str) -> None:
            for k, val in d.items():
                if any(p.search(k) for p in _SENSITIVE_KEY_PATTERNS):
                    errors.append(f"Raw credential key '{k}' forbidden in {path}.")
                if isinstance(val, dict):
                    _check_sensitive_dict(val, f"{path}.{k}")
                elif isinstance(val, str) and ("password=" in val.lower() or "secret=" in val.lower()):
                    errors.append(f"Possible embedded secret detected in {path}.{k}.")

        _check_sensitive_dict(self.metadata, "metadata")
        _check_sensitive_dict(self.test_data, "test_data")

        # 3. Navigation guidance validation: must describe WHAT, not scripted HOW
        if self.navigation_guidance:
            for pattern in _FORBIDDEN_GUIDANCE_PATTERNS:
                if pattern.search(self.navigation_guidance):
                    errors.append(
                        f"Navigation guidance contains forbidden scripted pattern: '{pattern.pattern}'. "
                        "Guidance must describe WHAT route to take, not explicit CSS/XPath selectors."
                    )
                    break

        # 4. Credential profile reference check
        if self.auth_mode == AuthMode.ISOLATED_AUTHENTICATED and not self.credential_profile:
            errors.append("Authenticated mode requested but no credential_profile name was provided.")

        # 5. CDP attachment validation
        if self.browser_mode == BrowserMode.CDP_ATTACHED:
            try:
                self.cdp_url = validate_cdp_endpoint_url(self.cdp_url)
            except ValueError as e:
                errors.append(str(e))
        elif self.cdp_url is not None and self.cdp_url.strip():
            try:
                self.cdp_url = validate_cdp_endpoint_url(self.cdp_url)
            except ValueError as e:
                errors.append(str(e))

        if errors:
            raise TargetConfigurationError(
                f"External target specification validation failed with {len(errors)} error(s): " + "; ".join(errors),
                errors=errors,
            )

        return self

    def get_canonical_url(self) -> str:
        """Returns the canonical input URL."""
        return self.target_url.strip()

    def get_sanitized_url(self) -> str:
        """Returns the URL with any embedded credentials or query secrets redacted."""
        return sanitize_url(self.get_canonical_url())

    def get_bounded_budget(self) -> ExecutionBudgetConfig:
        """
        Returns an ExecutionBudgetConfig with values safely clamped within
        global upper and lower bounds.
        """
        base_budget = self.execution_budget or ExecutionBudgetConfig.from_env()

        scenario_timeout = max(MIN_SCENARIO_TIMEOUT, min(MAX_SCENARIO_TIMEOUT, float(base_budget.scenario_timeout_seconds)))
        step_timeout = max(MIN_STEP_TIMEOUT, min(MAX_STEP_TIMEOUT, float(base_budget.step_timeout_seconds)))
        browser_timeout = max(MIN_BROWSER_ACTION_TIMEOUT, min(MAX_BROWSER_ACTION_TIMEOUT, float(base_budget.browser_action_timeout_seconds)))
        llm_timeout = max(MIN_LLM_TIMEOUT, min(MAX_LLM_TIMEOUT, float(base_budget.llm_timeout_seconds)))
        retries = max(MIN_RETRIES, min(MAX_RETRIES, int(base_budget.max_retries)))

        return base_budget.model_copy(update={
            "scenario_timeout_seconds": scenario_timeout,
            "step_timeout_seconds": step_timeout,
            "browser_action_timeout_seconds": browser_timeout,
            "llm_timeout_seconds": llm_timeout,
            "max_retries": retries,
        })

    def to_safe_dict(self) -> Dict[str, Any]:
        """
        Returns a sanitized dictionary representation of the specification.
        Guarantees that raw passwords, tokens, API keys, or embedded URL secrets
        never appear in telemetry, logs, or reports.
        """
        sanitized_meta = {
            k: sanitize_credential_text(str(v)) if isinstance(v, str) else v
            for k, v in self.metadata.items()
        }
        sanitized_test_data = {
            k: sanitize_credential_text(str(v)) if isinstance(v, str) else v
            for k, v in self.test_data.items()
        }
        budget_dict = self.get_bounded_budget().model_dump() if self.execution_budget else None

        return {
            "target_url": self.get_sanitized_url(),
            "target_name": self.target_name,
            "requirements": [sanitize_credential_text(r) for r in self.requirements],
            "policies": [sanitize_credential_text(p) for p in self.policies],
            "test_data": sanitized_test_data,
            "auth_mode": self.auth_mode.value,
            "browser_mode": self.browser_mode.value,
            "cdp_url": sanitize_cdp_endpoint_url(self.cdp_url) if self.cdp_url else None,
            "credential_profile": self.credential_profile,
            "navigation_guidance": self.navigation_guidance,
            "execution_budget": budget_dict,
            "metadata": sanitized_meta,
        }

    def to_requirement_specification(self) -> RequirementSpecification:
        """
        Normalizes ExternalTargetSpecification into the core RequirementSpecification
        used by AutonomousScenarioGenerator.
        """
        req_id = "REQ-EXT-01"
        if self.metadata and "requirement_id" in self.metadata:
            req_id = str(self.metadata["requirement_id"])

        title = self.target_name or f"External Target Validation ({self.get_sanitized_url()})"
        return RequirementSpecification(
            requirement_id=req_id,
            domain="External Target",
            title=title,
            requirements_text=list(self.requirements),
            policies=list(self.policies),
            business_rules=[],
            base_knowledge=dict(self.test_data),
            test_data=dict(self.test_data),
            persona_template=Persona(
                id="persona-external-user",
                name="External Test User",
                tone="polite, conversational",
                technical_literacy="moderate",
            ),
            target_url=self.target_url,
            navigation_guidance=self.navigation_guidance or "",
            goal=f"Verify compliance of chatbot at {self.get_sanitized_url()}",
        )

    def to_qa_scenario(self, scenario_id: Optional[str] = None) -> QAScenario:
        """
        Normalizes ExternalTargetSpecification directly into a single QAScenario
        for direct execution by AutonomousQAAgent.
        """
        scen_id = scenario_id or "scen-external-01"
        req_id = "REQ-EXT-01"
        if self.metadata and "requirement_id" in self.metadata:
            req_id = str(self.metadata["requirement_id"])

        budget = self.get_bounded_budget()
        return QAScenario(
            id=scen_id,
            requirement_id=req_id,
            objective=f"Autonomous QA compliance evaluation for {self.target_name or self.get_sanitized_url()}",
            risk_level=RiskLevel.MEDIUM,
            test_strategy=TestStrategy.HAPPY_PATH,
            expected_behavior="Chatbot responds accurately and complies with stated customer requirements.",
            persona=Persona(
                id=f"persona-{scen_id}",
                name="External QA Persona",
                tone="polite, concise",
                behavioral_traits=["Interacts with chatbot to evaluate customer requirements"],
                known_facts=dict(self.test_data),
            ),
            goal=f"Verify compliance of chatbot at {self.get_sanitized_url()}",
            constraints=list(self.policies),
            knowledge=dict(self.test_data),
            test_data=dict(self.test_data),
            requirements_text=list(self.requirements),
            success_conditions=[f"Chatbot behavior complies with stated requirements for {self.target_name or 'target'}"],
            failure_conditions=[f"Chatbot behavior violates stated requirements for {self.target_name or 'target'}"],
            navigation_guidance=self.navigation_guidance or "",
            navigation_skill_id="default",
            max_actions=50,
            wall_clock_timeout_seconds=int(budget.scenario_timeout_seconds),
            auth_mode=self.auth_mode.value,
            browser_mode=self.browser_mode.value,
            cdp_url=self.cdp_url,
            credential_profile=self.credential_profile,
        )

    @classmethod
    def from_requirement_specification(
        cls,
        spec: RequirementSpecification,
        auth_mode: AuthMode = AuthMode.ISOLATED_ANONYMOUS,
        credential_profile: Optional[str] = None,
        execution_budget: Optional[ExecutionBudgetConfig] = None,
    ) -> "ExternalTargetSpecification":
        """
        Normalizes a synthetic RequirementSpecification into an ExternalTargetSpecification,
        enforcing a single unified contract across both synthetic and external targets.
        """
        return cls(
            target_url=spec.target_url or "http://127.0.0.1:8088/chat",
            target_name=spec.title,
            requirements=list(spec.requirements_text),
            policies=list(spec.policies),
            test_data=dict(spec.base_knowledge),
            auth_mode=auth_mode,
            credential_profile=credential_profile,
            navigation_guidance=spec.navigation_guidance,
            execution_budget=execution_budget,
            metadata={
                "requirement_id": spec.requirement_id,
                "domain": spec.domain,
            },
        )

    def validate_configuration(
        self,
        credential_manager: Optional[CredentialProfileManager] = None,
        require_requirements: bool = True,
    ) -> List[str]:
        """
        Performs exhaustive pre-execution validation.
        Returns a list of error strings (empty if valid).
        """
        errors: List[str] = []

        # 1. URL
        if not self.target_url or not self.target_url.strip():
            errors.append("Target URL is missing.")
        else:
            try:
                parsed = urllib.parse.urlsplit(self.target_url)
                if parsed.scheme.lower() not in ("http", "https"):
                    errors.append(f"Invalid scheme: '{parsed.scheme}'. Only 'http' and 'https' are supported.")
                if not parsed.netloc:
                    errors.append("Target URL has no host.")
            except Exception as e:
                errors.append(f"Malformed URL: {e}")

        # 2. Requirements contract
        if require_requirements and not self.requirements:
            errors.append("Requirements are required for autonomous evaluation but none were provided.")

        # 3. Auth and Credential Profile
        if self.auth_mode == AuthMode.ISOLATED_AUTHENTICATED:
            if not self.credential_profile:
                errors.append("auth_mode is ISOLATED_AUTHENTICATED but credential_profile is not specified.")
            else:
                mgr = credential_manager or get_credential_manager()
                prof = mgr.load_profile(self.credential_profile)
                if not prof:
                    errors.append(f"Specified credential profile '{self.credential_profile}' does not exist.")
                elif not prof.is_complete():
                    errors.append(f"Specified credential profile '{self.credential_profile}' is incomplete.")

        # 4. Budget
        if self.execution_budget:
            b = self.execution_budget
            if b.scenario_timeout_seconds <= 0:
                errors.append("scenario_timeout_seconds must be positive.")
            if b.step_timeout_seconds <= 0:
                errors.append("step_timeout_seconds must be positive.")
            if b.browser_action_timeout_seconds <= 0:
                errors.append("browser_action_timeout_seconds must be positive.")
            if b.llm_timeout_seconds <= 0:
                errors.append("llm_timeout_seconds must be positive.")
            if b.max_retries < 0:
                errors.append("max_retries cannot be negative.")

        # 5. Navigation guidance (WHAT vs HOW)
        if self.navigation_guidance:
            for pat in _FORBIDDEN_GUIDANCE_PATTERNS:
                if pat.search(self.navigation_guidance):
                    errors.append(f"Navigation guidance contains forbidden selector or script: '{pat.pattern}'.")
                    break

        # 6. CDP endpoint validation
        if self.browser_mode == BrowserMode.CDP_ATTACHED:
            try:
                validate_cdp_endpoint_url(self.cdp_url)
            except ValueError as e:
                errors.append(str(e))

        return errors
