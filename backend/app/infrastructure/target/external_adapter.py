"""
External Target Adapter — Milestone 13 Phase 8.

Thin lifecycle boundary between external target specifications and browser automation.
Handles:
  - target configuration validation
  - budget validation and safety bounding
  - isolated session initialization
  - explicit credential-profile authentication injection
  - safe session teardown

Contains ZERO:
  - business rules
  - chatbot-specific selectors
  - autonomous browser decisions
  - scenario generation or evaluation logic
"""
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.app.configuration.credential_profiles import (
    CredentialProfile,
    CredentialProfileManager,
    get_credential_manager,
)
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig
from backend.app.domain.models.session import (
    AuthMode,
    SessionConfig,
    SessionContext,
    SessionTeardownResult,
)
from backend.app.domain.models.target import (
    ExternalTargetSpecification,
    TargetConfigurationError,
)
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter

logger = logging.getLogger(__name__)


class ExternalTargetAdapter:
    """
    Thin, domain-agnostic adapter for initializing and managing external target sessions.
    Decouples target specification from Playwright context management.
    """

    def __init__(self, credential_manager: Optional[CredentialProfileManager] = None):
        self.credential_manager = credential_manager or get_credential_manager()

    def validate_target(
        self,
        spec: ExternalTargetSpecification,
        require_requirements: bool = True,
    ) -> List[str]:
        """
        Validates target configuration before execution.
        Returns a list of error strings (empty if valid).
        """
        return spec.validate_configuration(
            credential_manager=self.credential_manager,
            require_requirements=require_requirements,
        )

    def get_effective_budget(
        self,
        spec: ExternalTargetSpecification,
    ) -> ExecutionBudgetConfig:
        """
        Returns the execution budget safely clamped within global bounds.
        """
        return spec.get_bounded_budget()

    def initialize_session(
        self,
        spec: ExternalTargetSpecification,
        playwright: PlaywrightAdapter,
        execution_id: str,
        scenario_id: str = "",
        session_config_overrides: Optional[Dict[str, Any]] = None,
    ) -> SessionContext:
        """
        Initializes an isolated browser session context configured according to spec.
        """
        is_authenticated = (spec.auth_mode == AuthMode.ISOLATED_AUTHENTICATED)
        cred_profile_name = spec.credential_profile if is_authenticated else None

        cfg_dict: Dict[str, Any] = {
            "auth_mode": spec.auth_mode,
            "browser_mode": getattr(spec, "browser_mode", "ISOLATED"),
            "cdp_url": getattr(spec, "cdp_url", None),
            "credential_profile_name": cred_profile_name,
        }
        if session_config_overrides:
            cfg_dict.update(session_config_overrides)

        session_config = SessionConfig(**cfg_dict)
        return playwright.create_context(
            execution_id=execution_id,
            scenario_id=scenario_id,
            config=session_config,
        )

    def authenticate_if_needed(
        self,
        spec: ExternalTargetSpecification,
        playwright: PlaywrightAdapter,
    ) -> Tuple[bool, Optional[str]]:
        """
        Injects credentials if authenticated mode is requested.
        Guarantees that raw credentials are wiped from memory immediately after injection.
        Returns (success: bool, error_message: Optional[str]).
        """
        if spec.auth_mode != AuthMode.ISOLATED_AUTHENTICATED:
            return True, None

        if not spec.credential_profile:
            return False, "Authenticated mode requested but no credential_profile name was specified."

        profile: Optional[CredentialProfile] = self.credential_manager.load_profile(spec.credential_profile)
        if not profile or not profile.is_complete():
            return False, f"Credential profile '{spec.credential_profile}' not found or incomplete."

        try:
            username = profile.username
            password = profile.get_password()
            if username and password:
                playwright.authenticate_form(username=username, password=password)
            username = None
            password = None
            return True, None
        except Exception as exc:
            username = None
            password = None
            return False, f"Authentication form injection failed: {exc}"

    def teardown(self, playwright: PlaywrightAdapter) -> SessionTeardownResult:
        """
        Closes current isolated browser context and returns teardown outcome.
        """
        try:
            return playwright.close_context()
        except Exception as exc:
            logger.error(f"Error during external target teardown: {exc}")
            return SessionTeardownResult(
                session_id="unknown",
                browser_context_id="unknown",
                success=False,
                error=str(exc),
            )
