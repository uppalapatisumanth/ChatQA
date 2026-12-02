import datetime
import logging
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field
from backend.app.domain.models.provider_policy import ExecutionMode, GEMINI_MODEL
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter

logger = logging.getLogger(__name__)


class PrivacyMode(str, Enum):
    LOCAL_ONLY = "LOCAL_ONLY"
    APPROVED_CLOUD_ONLY = "APPROVED_CLOUD_ONLY"
    MIXED = "MIXED"


class TaskType(str, Enum):
    NAVIGATION = "NAVIGATION"
    CONVERSATION = "CONVERSATION"
    EVALUATION_INTERPRETATION = "EVALUATION_INTERPRETATION"
    ORACLE_EVALUATION = "ORACLE_EVALUATION"          # Final verdict: Gemini-first
    REQUIREMENT_EXTRACTION = "REQUIREMENT_EXTRACTION"
    SCENARIO_GENERATION = "SCENARIO_GENERATION"
    DEFECT_SYNTHESIS = "DEFECT_SYNTHESIS"
    GENERAL = "GENERAL"


class BlockedAIProviderError(Exception):
    """Raised when a requested provider is blocked by privacy policy or configuration."""
    pass


class TaskProfile(str, Enum):
    REALTIME_FAST = "REALTIME_FAST"
    REASONING_STRONG = "REASONING_STRONG"
    LOCAL_PRIVATE = "LOCAL_PRIVATE"
    LOW_COST = "LOW_COST"


class TaskRoutingRule(BaseModel):
    task: TaskType
    preferred_provider: str
    model: Optional[str] = None
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    fallback_chain: List[str] = Field(default_factory=list, description="Ordered list of fallback provider keys")
    profile: TaskProfile = TaskProfile.REALTIME_FAST


class FallbackEvent(BaseModel):
    task: str
    primary_provider: str
    fallback_provider: str
    reason: str
    timestamp: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())


class ProviderFailureCategory(str, Enum):
    RATE_LIMIT_429 = "RATE_LIMIT_429"
    TIMEOUT = "TIMEOUT"
    AUTHENTICATION = "AUTHENTICATION"
    NETWORK_UNAVAILABLE = "NETWORK_UNAVAILABLE"
    MALFORMED_OUTPUT = "MALFORMED_OUTPUT"
    RUNTIME_ERROR = "RUNTIME_ERROR"


def classify_provider_error(err: Exception) -> Tuple[ProviderFailureCategory, float, str]:
    """
    Classifies a provider error into an operational category and determines cooldown seconds.
    Returns (category, cooldown_seconds, cleaned_reason).
    """
    err_str = str(err).lower()
    import re

    # 1. HTTP 429 / Rate limit / Quota exceeded
    if "429" in err_str or "quota" in err_str or "rate limit" in err_str or "resource_exhausted" in err_str:
        # If daily quota limit exceeded, place into extended cooldown (1 hour)
        if "perday" in err_str or "per_day" in err_str or "daily" in err_str:
            cooldown = 3600.0
        else:
            # Check if there is an explicit retry delay in milliseconds or seconds
            cooldown = 60.0
            match_ms = re.search(r"retry(?:\s+in|\s+delay)?(?:\s*[:=]?)?\s*(\d+(?:\.\d+)?)\s*ms\b", err_str)
            if match_ms:
                try:
                    cooldown = max(2.0, float(match_ms.group(1)) / 1000.0)
                except Exception:
                    cooldown = 5.0
            else:
                match = re.search(r"retry(?:\s+in|\s+delay)?(?:\s*[:=]?)?\s*(\d+(?:\.\d+)?)\s*s?\b", err_str)
                if match:
                    try:
                        cooldown = max(10.0, float(match.group(1)))
                    except Exception:
                        cooldown = 60.0
        return ProviderFailureCategory.RATE_LIMIT_429, cooldown, "Rate limit / quota exceeded (HTTP 429)"

    # 2. Timeout
    if isinstance(err, TimeoutError) or "timed out" in err_str or "timeout" in err_str:
        return ProviderFailureCategory.TIMEOUT, 30.0, "Request timed out"

    # 3. Authentication / Credential
    if (
        "401" in err_str
        or "403" in err_str
        or "unauthorized" in err_str
        or "api_key" in err_str
        or "forbidden" in err_str
        or "api key not configured" in err_str
    ):
        return ProviderFailureCategory.AUTHENTICATION, 300.0, "Authentication or API key error"

    # 4. Network / Unavailable
    if "connection" in err_str or "econnrefused" in err_str or "dns" in err_str or "503" in err_str or "unavailable" in err_str:
        return ProviderFailureCategory.NETWORK_UNAVAILABLE, 45.0, "Network or endpoint unavailable"

    # 5. Malformed Output
    if "json" in err_str or "validate" in err_str or "parse" in err_str or "schema" in err_str:
        return ProviderFailureCategory.MALFORMED_OUTPUT, 5.0, "Malformed structured output or JSON validation error"

    return ProviderFailureCategory.RUNTIME_ERROR, 20.0, f"Runtime error: {str(err)[:100]}"


class ModelRouter:
    """
    Configurable Task-Aware Model Router with Provider Resilience.
    Enforces privacy mode and handles graceful multi-step fallback escalation.
    Includes circuit-breaker cooldown for transient failures (especially 429 rate limits).
    Records all routing and fallback events with distinct telemetry.
    """

    LOCAL_PROVIDERS = {"ollama", "ollama_fast", "ollama_strong", "mock", "local", "heuristicranker", "default"}

    def __init__(
        self,
        privacy_mode: PrivacyMode = PrivacyMode.MIXED,
        default_provider: Optional[LLMProvider] = None,
        execution_mode: ExecutionMode = ExecutionMode.GEMINI_CERTIFIED,
    ):
        self.privacy_mode = privacy_mode
        self.execution_mode = execution_mode
        self._providers: Dict[str, LLMProvider] = {}
        self._routing_policy: Dict[TaskType, TaskRoutingRule] = {}
        self.fallback_history: List[FallbackEvent] = []
        self._startup_health_cache: Dict[str, bool] = {}
        self._cooldowns: Dict[str, float] = {}  # provider_key -> expiry unix timestamp
        self._cooldown_reasons: Dict[str, str] = {}

        if default_provider:
            self._providers["default"] = default_provider

    @property
    def default_provider(self) -> Optional[LLMProvider]:
        return self._providers.get("default")

    @default_provider.setter
    def default_provider(self, provider: LLMProvider) -> None:
        self._providers["default"] = provider

    def register_provider(self, name: str, provider: LLMProvider) -> None:
        self._providers[name.lower()] = provider

    def configure_routing_policy(self, rules: List[TaskRoutingRule]) -> None:
        for rule in rules:
            self._routing_policy[rule.task] = rule

    def set_task_rule(
        self,
        task: TaskType,
        preferred_provider: str,
        model: Optional[str] = None,
        fallback_provider: Optional[str] = None,
        fallback_chain: Optional[List[str]] = None,
        profile: TaskProfile = TaskProfile.REALTIME_FAST,
    ) -> None:
        self._routing_policy[task] = TaskRoutingRule(
            task=task,
            preferred_provider=preferred_provider,
            model=model,
            fallback_provider=fallback_provider,
            fallback_chain=fallback_chain or ([fallback_provider] if fallback_provider else []),
            profile=profile,
        )

    # --- Circuit Breaker / Cooldown Methods ---

    def is_provider_in_cooldown(self, provider_name: str) -> bool:
        """Returns True if the provider is currently in a cooldown window."""
        norm = provider_name.lower()
        import time
        now = time.time()
        expiry = self._cooldowns.get(norm, 0.0)
        if now < expiry:
            return True
        elif expiry > 0.0:
            # Cooldown has expired: re-enable provider
            self._cooldowns.pop(norm, None)
            reason = self._cooldown_reasons.pop(norm, "")
            logger.info(f"[CIRCUIT BREAKER] Provider '{provider_name}' cooldown expired. Re-enabled. (was: {reason})")
        return False

    def get_cooldown_remaining_seconds(self, provider_name: str) -> float:
        norm = provider_name.lower()
        import time
        expiry = self._cooldowns.get(norm, 0.0)
        remaining = expiry - time.time()
        return max(0.0, round(remaining, 1))

    def record_provider_failure(
        self,
        provider_name: str,
        error: Exception,
    ) -> Tuple[ProviderFailureCategory, float, str]:
        """
        Records a runtime failure for a provider, classifying the error and placing
        the provider into a transient cooldown window.
        """
        norm = provider_name.lower()
        import time
        category, cooldown_s, reason = classify_provider_error(error)
        now_ts = time.time()
        self._cooldowns[norm] = now_ts + cooldown_s
        self._cooldown_reasons[norm] = f"{category.value}: {reason}"
        failed_instance = self._providers.get(norm)
        if failed_instance:
            for k, p in self._providers.items():
                if p is failed_instance:
                    self._cooldowns[k.lower()] = now_ts + cooldown_s
                    self._cooldown_reasons[k.lower()] = f"{category.value}: {reason}"
        logger.warning(
            f"[CIRCUIT BREAKER] Provider '{provider_name}' entered {cooldown_s:.1f}s cooldown due to "
            f"{category.value} ({reason})."
        )
        return category, cooldown_s, reason

    def record_provider_success(self, provider_name: str) -> None:
        """Clears cooldown on verified provider success."""
        norm = provider_name.lower()
        succ_instance = self._providers.get(norm)
        if succ_instance:
            for k, p in self._providers.items():
                if p is succ_instance:
                    self._cooldowns.pop(k.lower(), None)
                    self._cooldown_reasons.pop(k.lower(), None)
        else:
            self._cooldowns.pop(norm, None)
            self._cooldown_reasons.pop(norm, None)

    def is_provider_allowed(self, provider_name: str) -> bool:
        normalized = provider_name.lower()
        if self.privacy_mode == PrivacyMode.LOCAL_ONLY:
            return normalized in self.LOCAL_PROVIDERS or normalized.startswith("ollama")

        # In GEMINI_CERTIFIED mode, OpenRouter is strictly blocked.
        # Real Ollama is blocked unless LOCAL_FALLBACK is enabled or LOCAL_ONLY privacy mode is set.
        if self.execution_mode == ExecutionMode.GEMINI_CERTIFIED:
            if "openrouter" in normalized:
                return False
            if "ollama" in normalized:
                prov = self._providers.get(normalized)
                if prov is not None and isinstance(prov, MockProvider):
                    return True
                return False
        return True

    def is_provider_available(self, provider_name: str) -> bool:
        """Checks privacy permission, cooldown state, and health check."""
        norm = provider_name.lower()
        if not self.is_provider_allowed(norm):
            return False
        if self.is_provider_in_cooldown(norm):
            return False
        provider = self._providers.get(norm)
        if not provider:
            return False
        if self._startup_health_cache.get(norm) is True:
            return True
        try:
            ok = bool(provider.health_check())
            if ok:
                self._startup_health_cache[norm] = True
            return ok
        except Exception:
            return False

    def get_provider_for_task(
        self,
        task: TaskType = TaskType.GENERAL,
        preferred_provider: Optional[str] = None,
        profile: Optional[TaskProfile] = None,
    ) -> LLMProvider:
        """
        Resolves provider for task considering routing policy, task profile, privacy mode,
        circuit breaker cooldown, and multi-step fallback chain.
        Never silently changes provider: logs and records FallbackEvent.
        """
        rule = self._routing_policy.get(task)
        effective_profile = profile or (rule.profile if rule else TaskProfile.REALTIME_FAST)

        # Profile-driven provider preference if not explicitly overridden
        if not preferred_provider:
            if rule and rule.preferred_provider:
                target_name = rule.preferred_provider
            elif effective_profile == TaskProfile.LOCAL_PRIVATE:
                target_name = "ollama"
            elif self.execution_mode == ExecutionMode.GEMINI_CERTIFIED and self.privacy_mode != PrivacyMode.LOCAL_ONLY:
                # Scope Addition E: Multi-Role Uniform Resolution to Gemini in GEMINI_CERTIFIED mode when unconfigured
                target_name = "gemini"
            elif effective_profile == TaskProfile.REASONING_STRONG and self.privacy_mode != PrivacyMode.LOCAL_ONLY:
                target_name = "gemini"
            elif effective_profile == TaskProfile.REALTIME_FAST and self.privacy_mode != PrivacyMode.LOCAL_ONLY:
                target_name = "gemini"
            else:
                if effective_profile == TaskProfile.REALTIME_FAST and "ollama_fast" in self._providers:
                    target_name = "ollama_fast"
                elif effective_profile == TaskProfile.REASONING_STRONG and "ollama_strong" in self._providers:
                    target_name = "ollama_strong"
                else:
                    target_name = "ollama"
        else:
            target_name = preferred_provider

        target_name = target_name.lower()

        # 1. Privacy & Mode Enforcement
        if not self.is_provider_allowed(target_name):
            if "openrouter" in target_name and self.execution_mode == ExecutionMode.GEMINI_CERTIFIED:
                raise BlockedAIProviderError(
                    f"BLOCKED_AI_PROVIDER: OpenRouter is strictly blocked in GEMINI_CERTIFIED mode."
                )
            if self.privacy_mode == PrivacyMode.LOCAL_ONLY:
                raise BlockedAIProviderError(
                    f"BLOCKED_AI_PROVIDER: PrivacyMode is LOCAL_ONLY. Remote provider '{target_name}' cannot be used."
                )
            raise BlockedAIProviderError(f"BLOCKED_AI_PROVIDER: Provider '{target_name}' is not allowed by policy.")

        provider = self._providers.get(target_name)

        # 2. Check Provider Availability (not in cooldown, healthy)
        if provider:
            if not self.is_provider_in_cooldown(target_name):
                try:
                    if provider.health_check():
                        return provider
                    else:
                        # Health check returned False or failed
                        err = getattr(provider, "last_error", None) or RuntimeError(f"Health check failed for provider '{target_name}'")
                        self.record_provider_failure(target_name, err)
                except Exception as hc_err:
                    self.record_provider_failure(target_name, hc_err)
            else:
                # Already in cooldown
                pass

        # 3. Multi-Step Fallback Escalation Chain
        candidates: List[str] = []
        if rule and rule.fallback_chain:
            candidates.extend(rule.fallback_chain)
        elif rule and rule.fallback_provider:
            candidates.append(rule.fallback_provider)

        # Standard default fallbacks if not explicitly chained and authorized by execution mode
        if self.execution_mode == ExecutionMode.LOCAL_FALLBACK or self.privacy_mode == PrivacyMode.LOCAL_ONLY:
            if "ollama_fast" in self._providers and "ollama_fast" not in candidates and target_name != "ollama_fast":
                candidates.append("ollama_fast")
            if "ollama" not in candidates and target_name != "ollama":
                candidates.append("ollama")
        if "mock" not in candidates and target_name != "mock":
            candidates.append("mock")

        for fallback_candidate in candidates:
            cand_norm = fallback_candidate.lower()
            if cand_norm == target_name:
                continue
            if not self.is_provider_allowed(cand_norm):
                continue
            if self.is_provider_in_cooldown(cand_norm):
                continue
            candidate_p = self._providers.get(cand_norm)
            if candidate_p is provider:
                continue
            if candidate_p and candidate_p.health_check():
                cooldown_info = f" (in cooldown: {self._cooldown_reasons.get(target_name, 'active cooldown')})" if self.is_provider_in_cooldown(target_name) else ""
                reason = f"Primary provider '{target_name}' was unavailable or unhealthy.{cooldown_info}"
                event = FallbackEvent(
                    task=task.value if hasattr(task, "value") else str(task),
                    primary_provider=target_name,
                    fallback_provider=cand_norm,
                    reason=reason,
                )
                self.fallback_history.append(event)
                logger.warning(
                    f"FALLBACK: Task '{task}' switched from '{target_name}' to '{cand_norm}' because primary was unavailable."
                )
                return candidate_p

        # 4. If provider exists but in cooldown and no fallback worked, return provider
        if provider:
            return provider

        # 5. Default or Mock fallback
        if "default" in self._providers and self.is_provider_allowed("default"):
            return self._providers["default"]
        if "mock" in self._providers:
            return self._providers["mock"]

        raise BlockedAIProviderError(f"BLOCKED_AI_PROVIDER: No available healthy provider for task '{task}'.")

    def _map_role_and_task(self, role: TaskProfile, task_name: str) -> TaskType:
        """
        Maps a role and optional explicit task_name to the appropriate TaskType.
        Explicit task names take precedence. Unrelated REASONING_STRONG tasks default
        strictly to EVALUATION_INTERPRETATION.
        """
        if task_name == "ORACLE_EVALUATION":
            return TaskType.ORACLE_EVALUATION
        if task_name == "SCENARIO_GENERATION":
            return TaskType.SCENARIO_GENERATION
        if task_name == "REQUIREMENT_EXTRACTION":
            return TaskType.REQUIREMENT_EXTRACTION
        if task_name == "DEFECT_SYNTHESIS":
            return TaskType.DEFECT_SYNTHESIS
        if task_name in ("COMPLEX_REASONING", "COMPLEX_POLICY_EVALUATION"):
            return TaskType.EVALUATION_INTERPRETATION
        if task_name in ("NORMAL_CHAT_RESPONSE", "CONVERSATION"):
            return TaskType.CONVERSATION
        if task_name in ("NORMAL_BROWSER_DECISION", "NAVIGATION"):
            return TaskType.NAVIGATION

        task_type_map = {
            TaskProfile.REALTIME_FAST: TaskType.NAVIGATION,
            TaskProfile.REASONING_STRONG: TaskType.EVALUATION_INTERPRETATION,
            TaskProfile.LOCAL_PRIVATE: TaskType.CONVERSATION,
            TaskProfile.LOW_COST: TaskType.GENERAL,
        }
        return task_type_map.get(role, TaskType.GENERAL)

    def get_provider_for_role(
        self,
        role: TaskProfile = TaskProfile.REALTIME_FAST,
        task_name: str = "DECISION",
    ) -> LLMProvider:
        task_type = self._map_role_and_task(role, task_name)
        return self.get_provider_for_task(task=task_type, profile=role)

    def resolve_for_role(
        self,
        role: TaskProfile = TaskProfile.REALTIME_FAST,
        task_name: str = "DECISION",
    ) -> Tuple[LLMProvider, str, Dict[str, Any]]:
        """
        Resolves provider for role and returns (provider, provider_key, telemetry_metadata).
        Telemetry distinctly preserves:
          - requested_role
          - preferred_provider & preferred_model
          - selected_provider & selected_model (currently resolved candidate)
          - fallback_provider & fallback_model (if resolved via health-check fallback)
          - failure_reason
          - final_provider & final_model
        """
        prev_fallback_count = len(self.fallback_history)

        task_type = self._map_role_and_task(role, task_name)
        rule = self._routing_policy.get(task_type)

        preferred_key = (rule.preferred_provider if rule else "ollama").lower()
        preferred_p = self._providers.get(preferred_key)
        preferred_prov_name = preferred_p.__class__.__name__ if preferred_p else preferred_key
        preferred_model_name = getattr(preferred_p, "model", "unknown") if preferred_p else "unknown"

        provider = self.get_provider_for_task(task=task_type, profile=role)

        # Determine the key under which provider is registered, preserving semantic identity
        provider_key = preferred_key
        if self._providers.get(preferred_key.lower()) is provider:
            provider_key = preferred_key.lower()
        else:
            found_named = False
            for k, p in self._providers.items():
                if k != "default" and p is provider:
                    provider_key = k
                    found_named = True
                    break
            if not found_named and self._providers.get("default") is provider:
                provider_key = "default"

        final_prov_name = provider.__class__.__name__
        final_model_name = getattr(provider, "model", "mock-agent" if "Mock" in final_prov_name else "unknown")

        fb_provider = None
        fb_model = None
        fb_reason = None
        failure_category = None

        if len(self.fallback_history) > prev_fallback_count:
            last_fb = self.fallback_history[-1]
            fb_provider = last_fb.fallback_provider
            fb_model = getattr(provider, "model", "unknown")
            fb_reason = last_fb.reason
            if "cooldown" in last_fb.reason.lower() or "429" in last_fb.reason.lower():
                failure_category = ProviderFailureCategory.RATE_LIMIT_429.value
            else:
                failure_category = ProviderFailureCategory.RUNTIME_ERROR.value

        fb_candidate = (
            rule.fallback_provider
            if (rule and rule.fallback_provider)
            else (rule.fallback_chain[0] if (rule and rule.fallback_chain) else None)
        )

        meta = {
            "requested_role": role.value,
            "provider_key": provider_key,
            "preferred_provider": preferred_prov_name,
            "preferred_model": preferred_model_name,
            "selected_provider": final_prov_name,
            "selected_model": final_model_name,
            "fallback_provider": fb_provider,
            "fallback_model": fb_model,
            "fallback_reason": fb_reason,
            "failure_reason": fb_reason,
            "failure_category": failure_category,
            "final_provider": final_prov_name,
            "final_model": final_model_name,
            "fallback_candidate": fb_candidate,
        }
        return provider, meta

    def handle_runtime_failure(
        self,
        role: TaskProfile,
        failed_provider_key: str,
        error: Exception,
        task_name: str = "DECISION",
        remaining_budget_s: Optional[float] = None,
        min_budget_required: float = 5.0,
    ) -> Tuple[LLMProvider, str, Dict[str, Any]]:
        """
        Handles runtime execution failures (e.g. HTTP 429, timeout, malformed output).
        Places the failed provider into cooldown and resolves the next healthy candidate in chain.
        Stops fallback escalation if remaining execution budget is exhausted (< min_budget_required).
        Returns (next_provider, next_provider_key, updated_meta).
        """
        if remaining_budget_s is not None and remaining_budget_s < min_budget_required:
            raise TimeoutError(
                f"Execution budget exhausted: remaining {remaining_budget_s:.2f}s is below minimum required {min_budget_required}s to attempt fallback provider after failure of '{failed_provider_key}'."
            )

        category, cooldown_s, reason = self.record_provider_failure(failed_provider_key, error)

        task_type = self._map_role_and_task(role, task_name)
        rule = self._routing_policy.get(task_type)

        failed_p = self._providers.get(failed_provider_key.lower())
        failed_prov_name = failed_p.__class__.__name__ if failed_p else failed_provider_key
        failed_model_name = getattr(failed_p, "model", "unknown") if failed_p else "unknown"

        # Build candidate chain excluding the failed provider and any providers in cooldown
        candidates: List[str] = []
        if rule and rule.fallback_chain:
            candidates.extend(rule.fallback_chain)
        elif rule and rule.fallback_provider:
            candidates.append(rule.fallback_provider)

        # Local fallbacks are strictly gated on LOCAL_FALLBACK authorization or LOCAL_ONLY privacy mode
        if self.execution_mode == ExecutionMode.LOCAL_FALLBACK or self.privacy_mode == PrivacyMode.LOCAL_ONLY:
            if role != TaskProfile.REASONING_STRONG:
                if "ollama_fast" in self._providers and "ollama_fast" not in candidates:
                    candidates.append("ollama_fast")
                if "ollama" not in candidates:
                    candidates.append("ollama")
        if "mock" not in candidates:
            candidates.append("mock")

        chosen_provider: Optional[LLMProvider] = None
        chosen_key: str = "mock"

        for cand in candidates:
            cand_norm = cand.lower()
            if cand_norm == failed_provider_key.lower():
                continue
            if not self.is_provider_allowed(cand_norm):
                continue
            if self.is_provider_in_cooldown(cand_norm):
                continue
            p = self._providers.get(cand_norm)
            if p is failed_p:
                continue
            if p and p.health_check():
                chosen_provider = p
                chosen_key = cand_norm
                break

        if not chosen_provider:
            if "mock" in self._providers and self.is_provider_allowed("mock"):
                chosen_provider = self._providers["mock"]
                chosen_key = "mock"
            else:
                raise BlockedAIProviderError(
                    f"BLOCKED_AI_PROVIDER: No available healthy fallback provider for task '{task_type.value}' after failure of '{failed_provider_key}': {error}"
                )

        final_prov_name = chosen_provider.__class__.__name__ if chosen_provider else "unknown"
        final_model_name = getattr(chosen_provider, "model", "unknown") if chosen_provider else "unknown"

        fb_reason_str = f"Runtime {category.value} on {failed_prov_name}: {reason} (cooldown: {cooldown_s:.1f}s)"

        event = FallbackEvent(
            task=task_type.value,
            primary_provider=failed_provider_key,
            fallback_provider=chosen_key,
            reason=fb_reason_str,
        )
        self.fallback_history.append(event)

        meta = {
            "requested_role": role.value,
            "provider_key": chosen_key,
            "preferred_provider": failed_prov_name,
            "preferred_model": failed_model_name,
            "selected_provider": final_prov_name,
            "selected_model": final_model_name,
            "fallback_provider": failed_prov_name,
            "fallback_model": failed_model_name,
            "fallback_reason": fb_reason_str,
            "failure_reason": fb_reason_str,
            "failure_category": category.value,
            "final_provider": final_prov_name,
            "final_model": final_model_name,
            "fallback_candidate": rule.fallback_provider if rule else None,
            "remaining_execution_budget": remaining_budget_s,
        }
        return chosen_provider, chosen_key, meta



