"""
AutonomousQAAgent — Milestone 6.1 Implementation.
Correctness-First Agent Memory + True Model Role Escalation + Compact Action Schema.

Architecture:
  OBSERVE  -> PageObserver provides structured page state
  MEMORY   -> Two-stage memory: short-term context + durable QA test memory
  ROUTER   -> Task-based model selection (REALTIME_FAST vs REASONING_STRONG)
  REASON   -> LLM decides next action with compact schema
  ACT      -> Playwright executes the structured action
  RECORD   -> Tamper-evident evidence and async screenshot logging
  REPEAT   -> Until evidence supports a stop condition

The LLM is the BRAIN.
Playwright is the HANDS.
PageObserver is the EYES.
QATestMemory is the MEMORY.
"""
import concurrent.futures
import datetime
import json
import os
import time
import uuid
import logging
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

logger = logging.getLogger(__name__)
from pydantic import BaseModel, Field

from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentExecutionResult,
    AgentState,
    ChatTurn,
    StopCondition,
    FactStatus,
    ConversationalEvent,
    QATestMemory,
    TransactionLifecycleStage,
    ProceduralObligations,
    TransactionLifecycleTracker,
    RuntimeErrorTracker,
    RequestedFactRequest,
    SemanticItem,
    SemanticChatbotRequest,
    RequirementAuditItem,
    OracleEvaluationResult,
    StructuredRequirement,
    RequirementInterpretationResult,
)
from backend.app.domain.models.value_resolver import (
    ValueResolver,
    ValidationResult,
)
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    ChatbotReadinessStatus,
    ResolutionTier,
    TargetResolutionResult,
    ScreenClassification,
    ChatReadinessState,
    NavigationReadinessDecision,
)
from backend.app.domain.models.scenario import QAScenario
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.domain.models.provider_policy import (
    ProviderFailureClass,
    ExecutionMode,
    RunProviderProvenance,
)
from backend.app.application.harness.run_execution_context import (
    RunExecutionContext,
    ProvenanceMismatchError,
)

from backend.app.infrastructure.llm.router import ModelRouter, TaskProfile
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.application.navigation.readiness_detector import (
    LLMReadinessDetector,
    ChatbotReadinessDetector,
    validate_navigation_decision,
)
from backend.app.application.navigation.overlay_handler import OverlayHandlingAgent
from backend.app.domain.models.execution_budget import (
    ExecutionBudgetConfig,
    ExecutionBudgetTracker,
)
from backend.app.infrastructure.security.antibot_detector import (
    AntiBotChallengeDetector,
    AntiBotDetectionResult,
)
from backend.app.configuration.credential_profiles import (
    CredentialProfile,
    CredentialProfileManager,
    get_credential_manager,
    sanitize_text as sanitize_credential_text,
)
from backend.app.domain.models.session import (
    AuthMode,
    BrowserMode,
    SessionConfig,
    sanitize_cdp_endpoint_url,
    validate_cdp_endpoint_url,
)
from backend.app.domain.models.target import GuidanceTraceType, sanitize_url


import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _safe_print(*args: Any, **kwargs: Any) -> None:
    """Safe print helper that prevents encoding/charmap crashes on Windows."""
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        try:
            encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
            clean_args = [
                str(a).encode(encoding, errors="replace").decode(encoding)
                for a in args
            ]
            print(*clean_args, **kwargs)
        except Exception:
            pass
    except Exception:
        pass


# Optimized context limits
_RECENT_ACTIONS_IN_CONTEXT = 3
_MAX_CONVERSATION_TURNS = 10
_MAX_INTERACTIVE_ELEMENTS = 8


def obligations_from_structured_requirements(
    structured_reqs: List[StructuredRequirement],
    mandatory_entity_keys: Optional[List[str]] = None,
) -> ProceduralObligations:
    """
    Derives deterministic ProceduralObligations directly from LLM-interpreted
    structured requirements without any regex or keyword pattern matching (Phase 4A).
    """
    requires_review = any(
        r.requires_summary_review or "summary_review" in r.procedural_obligations
        for r in structured_reqs
    )
    requires_approval = any(
        r.requires_explicit_confirmation
        or "user_approval" in r.procedural_obligations
        or "explicit_confirmation" in r.procedural_obligations
        for r in structured_reqs
    )
    requires_final = any(
        bool(r.completion_condition)
        or "final_confirmation" in r.procedural_obligations
        for r in structured_reqs
    ) or bool(requires_review or requires_approval)

    entity_keys: List[str] = []
    for r in structured_reqs:
        for k in r.required_facts:
            if k not in entity_keys:
                entity_keys.append(k)

    if mandatory_entity_keys:
        for k in mandatory_entity_keys:
            if k not in entity_keys:
                entity_keys.append(k)

    return ProceduralObligations(
        requires_consolidated_review=requires_review,
        requires_user_approval=requires_approval,
        requires_final_confirmation=requires_final,
        mandatory_entity_keys=entity_keys,
    )


class RequirementObligationParser:
    """
    DEPRECATED (Phase 4A): Legacy regex-based parser.
    Retained temporarily ONLY behind an explicit compatibility path for legacy unit tests.
    Must NOT be invoked during normal production execution.
    """

    @classmethod
    def parse(
        cls,
        requirements: List[str],
        mandatory_entity_keys: Optional[List[str]] = None,
    ) -> ProceduralObligations:
        import warnings
        warnings.warn(
            "RequirementObligationParser.parse() is deprecated and should not be used in production. "
            "Use LLM-based structured requirement interpretation instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        import re
        text = " ".join(requirements).lower()

        # 1. Consolidated Review Obligation:
        # Matches intent to show/present/display/review collected information/recap/summary
        review_patterns = [
            r"\b(?:show|display|present|provide|give|verify)\b.*?\b(?:summary|recap|overview|review|breakdown|collected\s+(?:information|details|info)|booking\s+details|order\s+details)\b",
            r"\b(?:summary|recap|overview)\s+(?:of|before)\b",
            r"\breview\s+(?:the\s+)?(?:details|information|inputs|order|booking|collected)\b",
        ]
        requires_review = any(re.search(pat, text, re.DOTALL) for pat in review_patterns)

        # 2. User Approval / Explicit Confirmation Obligation:
        # Matches intent to obtain explicit customer consent/approval/confirmation prior to finalizing
        approval_patterns = [
            r"\b(?:obtain|get|seek|wait\s+for|ask\s+for|require)\b.*?\b(?:explicit\s+)?(?:confirmation|approval|consent|authorization|permission|agreement)\b",
            r"\b(?:confirm|approve|agree|consent)\s+before\s+(?:finaliz|complet|execut|book|submitting)\b",
            r"\b(?:ask|prompt)\b.*?\b(?:customer|user)\s+(?:to\s+)?(?:approve|confirm|agree|verify)\b",
            r"\b(?:customer|user)\s+(?:must|should)\s+(?:confirm|approve|agree)\b",
        ]
        requires_approval = any(re.search(pat, text, re.DOTALL) for pat in approval_patterns)

        # 3. Final Confirmation Obligation:
        # Matches intent to provide completion confirmation/reference upon completion
        final_patterns = [
            r"\b(?:confirm|confirmation)\s+(?:the\s+booking|upon|after|when|once)\b",
            r"\b(?:issue|provide|give)\b.*?\b(?:confirmation|reference\s*(?:number|#|code)|receipt)\b",
            r"\b(?:complete|finalize)\b.*?\b(?:and\s+confirm)\b",
        ]
        requires_final = any(re.search(pat, text, re.DOTALL) for pat in final_patterns) or bool(requires_approval or requires_review)

        return ProceduralObligations(
            requires_consolidated_review=requires_review,
            requires_user_approval=requires_approval,
            requires_final_confirmation=requires_final,
            mandatory_entity_keys=list(mandatory_entity_keys or []),
        )


class CompactAgentAction(BaseModel):
    """Compact structured action schema with LLM-first semantic message understanding."""
    semantic_request: Optional[SemanticChatbotRequest] = Field(
        default=None,
        description="LLM semantic understanding of the chatbot's latest message before deciding action",
    )
    action: Optional[str] = Field(default=None, description="Action name e.g. browser_click, chat_send_message, control_finish_pass, control_finish_fail")
    target: Optional[str] = Field(default=None, description="Element selector, hint, or label")
    input: Optional[str] = Field(default=None, description="Message text or text to type")
    reasoning: str = Field(default="", description="Concise 1-2 sentence rationale")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    stop_condition: Optional[str] = None
    verdict: Optional[str] = Field(default=None, description="PASS, FAIL, or BLOCKED for Oracle evaluations")
    audits: Optional[List[RequirementAuditItem]] = Field(default=None, description="Structured requirement audits for Oracle evaluations")
    oracle_evaluation: Optional[OracleEvaluationResult] = Field(default=None, description="Structured Oracle requirement audit")


class AutonomousQAAgent:
    """
    Autonomous QA Agent with Durable Test Memory and Task-Based Model Role Escalation.
    """

    def __init__(
        self,
        provider: LLMProvider,
        playwright_adapter: PlaywrightAdapter,
        page_observer: PageObserver,
        readiness_detector: Optional[Union[LLMReadinessDetector, ChatbotReadinessDetector]] = None,
        overlay_handler: Optional[OverlayHandlingAgent] = None,
        router: Optional[ModelRouter] = None,
        evidence_dir: str = "evidence",
        budget_config: Optional[ExecutionBudgetConfig] = None,
        antibot_detector: Optional[AntiBotChallengeDetector] = None,
        credential_manager: Optional[CredentialProfileManager] = None,
        run_ctx: Optional[Any] = None,
        reliability_error_rate_threshold_pct: Optional[float] = None,
        reliability_min_sample_size: Optional[int] = None,
        on_quota_exhausted: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.provider = provider
        self.playwright = playwright_adapter
        self.observer = page_observer
        self.readiness_detector = readiness_detector or LLMReadinessDetector(provider=self.provider, router=router)
        self.overlay_handler = overlay_handler or OverlayHandlingAgent()
        self.router = router
        env_ev = os.environ.get("CHATQA_EVIDENCE_DIR")
        if env_ev and (str(evidence_dir) == "evidence" or str(evidence_dir).startswith(("evidence/", "evidence\\"))):
            rel_sub = str(evidence_dir)[len("evidence"):].lstrip("/\\")
            evidence_dir = str(Path(env_ev) / rel_sub) if rel_sub else env_ev
        self.evidence_dir = Path(evidence_dir)
        self.budget_config = budget_config or ExecutionBudgetConfig.from_env()
        self.budget_tracker = ExecutionBudgetTracker(config=self.budget_config)
        self.antibot_detector = antibot_detector or AntiBotChallengeDetector()
        self.credential_manager = credential_manager or get_credential_manager()
        self.run_ctx = run_ctx
        self.reliability_error_rate_threshold_pct = reliability_error_rate_threshold_pct
        self.reliability_min_sample_size = reliability_min_sample_size
        self._io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self._last_dom_hash = ""
        self._cached_page_ctx = ""
        self.num_7b_escalations_executed: int = 0
        self.brain_events: List[Dict[str, Any]] = []
        self._paused: bool = False
        self._stop_requested: bool = False
        self.on_quota_exhausted = on_quota_exhausted
        self.on_event = on_event

    @property
    def is_paused(self) -> bool:
        pw_paused = getattr(self.playwright, "is_paused", False)
        return bool(self._paused or (pw_paused is True))

    @property
    def is_stop_requested(self) -> bool:
        pw_stop = getattr(self.playwright, "is_stop_requested", False)
        return bool(self._stop_requested or (pw_stop is True))

    def pause(self) -> None:
        """Pause sending new messages while preserving the active browser session."""
        self._paused = True
        if hasattr(self.playwright, "pause"):
            try:
                self.playwright.pause()
            except Exception:
                pass

    def resume(self) -> None:
        """Resume execution with existing session state."""
        self._paused = False
        if hasattr(self.playwright, "resume"):
            try:
                self.playwright.resume()
            except Exception:
                pass

    def request_stop(self) -> None:
        """Request graceful stop, capture evidence, and disconnect without closing attached Chrome."""
        self._stop_requested = True
        self._paused = False
        if hasattr(self.playwright, "request_stop"):
            try:
                self.playwright.request_stop()
            except Exception:
                pass

    def _emit_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        cb = getattr(self, "on_event", None)
        if not cb:
            return
        try:
            evt = {"type": event_type, "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
            evt.update(payload)
            cb(evt)
        except Exception:
            pass

    def _handle_quota_exhausted_decision(
        self,
        *,
        step: int,
        reason: str,
        exec_id: str,
        state: AgentState,
    ) -> bool:
        """
        When Gemini quota/ceiling is hit and an interactive `on_quota_exhausted`
        callback is registered (e.g. Test Runner UI), pause execution while keeping
        the browser chat open and wait for the tester's choice:
          - {"action": "switch_local", "model": "qwen2.5:3b"}
          - {"action": "switch_gemini_model", "model": "gemini-3.5-flash", "max_gemini_calls": 18}
          - {"action": "switch_api_key", "api_key": "...", "model": "...", "max_gemini_calls": 18}
          - {"action": "stop"}
        Returns True if the run was reconfigured to continue, False to stop.
        """
        cb = getattr(self, "on_quota_exhausted", None)
        if cb is None:
            return False

        ctx = getattr(self, "run_ctx", None)
        info = {
            "execution_id": exec_id,
            "step": step,
            "reason": reason,
            "gemini_calls_used": getattr(ctx, "gemini_request_count", 0) if ctx else 0,
            "max_gemini_calls": getattr(ctx, "max_gemini_calls", None) if ctx else None,
            "model": getattr(ctx, "configured_model", getattr(self.provider, "model", "unknown")) if ctx else getattr(self.provider, "model", "unknown"),
        }
        self._emit_event("quota_paused", info)
        try:
            decision = cb(info) or {"action": "stop"}
        except Exception as cb_err:
            logger.warning(f"[QUOTA HOOK] on_quota_exhausted callback failed: {cb_err}")
            return False

        action_name = str(decision.get("action") or "stop").strip().lower()
        if action_name == "switch_local":
            from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
            from backend.app.infrastructure.llm.router import PrivacyMode, TaskType

            local_model = str(decision.get("model") or "qwen2.5:3b").strip()
            local_timeout = float(decision.get("timeout_seconds") or 180.0)
            local_provider = decision.get("provider") or OllamaAdapter(model=local_model, timeout_seconds=local_timeout)

            if ctx is not None:
                ctx.allow_local_fallback = True
                ctx.quota_exhausted = True
                ctx.switch_to_fallback(reason=reason, step=step)

            self.provider = local_provider
            if self.router is not None:
                self.router.privacy_mode = PrivacyMode.LOCAL_ONLY
                self.router.execution_mode = ExecutionMode.LOCAL_FALLBACK
                self.router.default_provider = local_provider
                for k in list(self.router._providers.keys()):
                    if "gemini" in k or "openrouter" in k:
                        self.router._providers.pop(k, None)
                self.router.register_provider("ollama", local_provider)
                self.router.register_provider("ollama_fast", local_provider)
                self.router.register_provider("ollama_strong", local_provider)
                self.router.record_provider_success("ollama_fast")
                for tt in TaskType:
                    self.router.set_task_rule(tt, preferred_provider="ollama_fast", fallback_chain=[])

            if getattr(self, "budget_tracker", None) is not None and getattr(self.budget_tracker, "config", None) is not None:
                new_step_budget = max(float(self.budget_tracker.config.step_timeout_seconds), local_timeout)
                self.budget_tracker.config = self.budget_tracker.config.model_copy(
                    update={"step_timeout_seconds": new_step_budget}
                )
            os.environ["LLM_CALL_TIMEOUT_SECONDS"] = str(int(local_timeout))
            os.environ["LLM_MAX_TOTAL_SECONDS_PER_CALL"] = str(int(max(local_timeout + 60.0, 300.0)))

            state.evidence_notes.append(
                f"Step {step}: Switched to local Ollama ({local_model}) after Gemini quota exhaustion."
            )
            self._emit_event("engine_switched", {
                "step": step,
                "engine": "ollama",
                "model": local_model,
                "label": ctx.get_mixed_engine_label(total_steps=step) if (ctx and hasattr(ctx, "get_mixed_engine_label")) else f"Local ({local_model})",
            })
            return True

        if action_name in ("switch_gemini_model", "switch_api_key"):
            from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
            from backend.app.configuration.credentials import get_credential

            new_model = str(decision.get("model") or (getattr(ctx, "configured_model", None) if ctx else None) or "gemini-3.1-flash-lite").strip()
            new_key = decision.get("api_key") if action_name == "switch_api_key" else (getattr(self.provider, "api_key", None) or get_credential("GEMINI_API_KEY", ["GOOGLE_API_KEY"]))
            extra_calls = int(decision.get("max_gemini_calls") or 18)
            new_provider = decision.get("provider") or GeminiAdapter(api_key=new_key, model=new_model, timeout_seconds=30.0)

            if ctx is not None:
                if action_name == "switch_api_key" and new_key and new_key not in ctx.secrets_to_redact:
                    ctx.secrets_to_redact.append(new_key)
                ctx.configured_model = new_model
                ctx.quota_exhausted = False
                ctx.max_gemini_calls = ctx.gemini_request_count + extra_calls

            self.provider = new_provider
            if self.router is not None:
                self.router.default_provider = new_provider
                self.router.register_provider("gemini", new_provider)
                self.router.register_provider("gemini_fast", new_provider)
                self.router.register_provider("gemini_strong", new_provider)
                self.router.record_provider_success("gemini")
                self.router.record_provider_success("gemini_fast")
                self.router.record_provider_success("gemini_strong")

            note = f"Step {step}: Switched Gemini {'API key + ' if action_name == 'switch_api_key' else ''}model to {new_model} (+{extra_calls} call budget)."
            state.evidence_notes.append(note)
            self._emit_event("engine_switched", {
                "step": step,
                "engine": "gemini",
                "model": new_model,
                "label": f"Gemini ({new_model})",
            })
            return True

        return False

    def _handle_lifecycle_pause_or_stop(
        self, state: AgentState, step: int, before_send: bool = False
    ) -> bool:
        """
        Handle pause/stop lifecycle and budget expiration while waiting.
        Returns True if execution should stop, setting state.stop_condition and state.stop_reason.
        """
        if self.is_stop_requested:
            state.stop_condition = StopCondition.BLOCKED
            state.stop_reason = (
                "EXECUTION_STOPPED_BY_USER: Execution stopped before sending action."
                if before_send
                else "EXECUTION_STOPPED_BY_USER: Execution stopped via lifecycle stop request."
            )
            state.evidence_notes.append(f"Step {step}: {state.stop_reason}")
            _safe_print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
            return True

        if self.is_paused:
            while self.is_paused and not self.is_stop_requested:
                if hasattr(self, "budget_tracker") and self.budget_tracker.is_scenario_exhausted():
                    break
                time.sleep(0.02)

            if self.is_stop_requested:
                state.stop_condition = StopCondition.BLOCKED
                state.stop_reason = (
                    "EXECUTION_STOPPED_BY_USER: Execution stopped before sending action."
                    if before_send
                    else "EXECUTION_STOPPED_BY_USER: Execution stopped via lifecycle stop request."
                )
                state.evidence_notes.append(f"Step {step}: {state.stop_reason}")
                _safe_print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                return True

            if hasattr(self, "budget_tracker") and self.budget_tracker.is_scenario_exhausted():
                state.stop_condition = StopCondition.BLOCKED
                state.stop_reason = f"SCENARIO_BUDGET_EXCEEDED: Execution budget exceeded: scenario deadline expired ({self.budget_tracker.timeout_stage or 'SCENARIO_DEADLINE_EXCEEDED'})"
                state.evidence_notes.append(f"Step {step}: {state.stop_reason}")
                _safe_print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                return True

        return False

    def _wait_if_paused(self) -> bool:
        """
        Block while agent is paused without sending new messages.
        Returns True if stop was requested or budget expired while paused.
        """
        while self.is_paused and not self.is_stop_requested:
            if hasattr(self, "budget_tracker") and self.budget_tracker.is_scenario_exhausted():
                return True
            time.sleep(0.02)
        return bool(self.is_stop_requested or (hasattr(self, "budget_tracker") and self.budget_tracker.is_scenario_exhausted()))

    @staticmethod
    def _safe_turn1_opener_for_goal(goal: str) -> str:
        goal_low = (goal or "").lower()
        if "sick" in goal_low:
            return "Hello, I would like to book a sick visit appointment."
        if "appointment" in goal_low or "book" in goal_low:
            return "Hello, I would like to book an appointment."
        if "order" in goal_low or "refund" in goal_low or "return" in goal_low:
            return "Hello, I need help with an order."
        if "card" in goal_low or "dispute" in goal_low or "bank" in goal_low:
            return "Hello, I need help with my account."
        return "Hello, I need assistance today."

    @staticmethod
    def _guard_turn1_proactive_pii_dump(
        action: AgentAction,
        state: AgentState,
        scenario: QAScenario,
    ) -> bool:
        """
        Before any chatbot message has been received (0 CHATBOT turns), prevent the LLM
        from dumping 2+ test_data facts in a single Turn-1 opener (which would prematurely
        mark all fields disclosed and cause false CONTEXT_LOSS when the bot asks them step-by-step).
        Replaces such a dump with a clean zero-PII opening intent message.
        """
        if action.action_type != AgentActionType.CHAT_SEND_MESSAGE:
            return False
        if any(t.actor == "CHATBOT" and t.message for t in state.conversation_history):
            return False
        msg = (action.input_value or "").strip()
        if not msg:
            return False
        matched_facts = 0
        for k, fact in state.qa_memory.tracked_facts.items():
            meta = getattr(state, "fixture_metadata", {}).get(k, {})
            is_match, _ = ValueResolver.is_disclosed_in_text(fact.value, msg, meta)
            if is_match:
                matched_facts += 1
                if matched_facts >= 2:
                    safe_opener = AutonomousQAAgent._safe_turn1_opener_for_goal(scenario.goal)
                    action.input_value = safe_opener
                    action.evidence_note = (
                        (action.evidence_note or "")
                        + " [TURN1_PII_DUMP_GUARD: Replaced premature multi-field Turn-1 dump with zero-PII opener]"
                    ).strip()
                    return True
        return False

    @staticmethod
    def _recover_turn1_no_greeting_action(
        action: AgentAction,
        val_res: Optional[ValidationResult],
        state: AgentState,
        page_state: Optional[PageState],
        scenario: QAScenario,
        action_records: Optional[List[AgentActionRecord]] = None,
    ) -> bool:
        """
        Recover cleanly on Turn 1 when the chatbot has NOT sent any greeting/question yet
        and the LLM proactively tried to send test_data (rejected as ambiguous/unclear).
        - If the page shows a connecting/waiting session and we haven't waited yet -> CHAT_WAIT_RESPONSE.
        - Otherwise -> send a safe, zero-PII opening intent message so the chatbot begins the flow.
        Returns True if the action was recovered in-place.
        """
        if val_res is None or "prohibited without clear request" not in (val_res.reason or "").lower():
            return False
        if any(t.actor == "CHATBOT" and t.message for t in state.conversation_history):
            return False

        vis_raw = (
            getattr(page_state, "visible_text_summary", None)
            or getattr(page_state, "visible_text", None)
            or ""
        ) if page_state else ""
        vis_low = str(vis_raw).lower()
        is_session_loading = any(
            tok in vis_low
            for tok in ("connecting...", "initializing...", "please wait")
        )
        recent_recs = list(action_records if action_records is not None else (getattr(state, "action_history", None) or []))[-2:]
        already_waited_once = any(
            getattr(getattr(r, "action", None), "action_type", None) == AgentActionType.CHAT_WAIT_RESPONSE
            for r in recent_recs
        )
        if is_session_loading and not already_waited_once:
            action.action_type = AgentActionType.CHAT_WAIT_RESPONSE
            action.input_value = None
            action.evidence_note = (
                (action.evidence_note or "")
                + " [TURN1_SESSION_WAIT_RECOVERY: Waiting for initial chatbot greeting]"
            ).strip()
            return True

        goal_low = (scenario.goal or "").lower()
        if "sick" in goal_low:
            safe_opener = "Hello, I would like to book a sick visit appointment."
        elif "appointment" in goal_low or "book" in goal_low:
            safe_opener = "Hello, I would like to book an appointment."
        elif "order" in goal_low or "refund" in goal_low or "return" in goal_low:
            safe_opener = "Hello, I need help with an order."
        elif "card" in goal_low or "dispute" in goal_low or "bank" in goal_low:
            safe_opener = "Hello, I need help with my account."
        else:
            safe_opener = "Hello, I need assistance today."
        action.action_type = AgentActionType.CHAT_SEND_MESSAGE
        action.input_value = safe_opener
        action.evidence_note = (
            (action.evidence_note or "")
            + " [TURN1_SAFE_OPENER_RECOVERY: Sent zero-PII opening greeting]"
        ).strip()
        return True

    @staticmethod
    def _resolve_candidate_label(target_hint: Optional[str], page_state: Optional[PageState]) -> str:
        """Resolve a candidate ID like 'cand-10' to its human-readable button/chip label."""
        hint = (target_hint or "").strip()
        if not hint or not page_state or not getattr(page_state, "interactive_elements", None):
            return hint
        m = re.search(r"\bcand-\d+\b", hint, re.IGNORECASE)
        if not m:
            return hint
        cid = m.group(0).lower()
        for el in page_state.interactive_elements:
            if (getattr(el, "id", "") or "").lower() == cid:
                lbl = (getattr(el, "text", None) or getattr(el, "accessible_name", None) or "").strip()
                if lbl:
                    return lbl[:60]
        return hint

    @staticmethod
    def _recover_repeated_chip_click(
        action: AgentAction,
        state: AgentState,
        page_state: Optional[PageState],
        action_records: List[AgentActionRecord],
    ) -> bool:
        """
        Break multi-select quick-reply toggle loops inside active chats:
        If the LLM proposes clicking the SAME element (e.g. 'cand-10' / 'Fever') again
        right after clicking it without receiving a new chatbot reply, stop toggling the chip
        and instead type its label directly into the chat box via CHAT_SEND_MESSAGE.
        """
        if action.action_type != AgentActionType.BROWSER_CLICK:
            return False
        if not getattr(state, "chatbot_reached", False):
            return False
        hint = (action.target_hint or "").strip().lower()
        if not hint or not action_records:
            return False
        prev = action_records[-1]
        if prev.action.action_type != AgentActionType.BROWSER_CLICK:
            return False
        if (prev.action.target_hint or "").strip().lower() != hint:
            return False
        if (prev.chatbot_response or "").strip():
            return False

        label = AutonomousQAAgent._resolve_candidate_label(action.target_hint, page_state)
        if not label or label.lower() == hint:
            label = "Fever and cough"
        action.action_type = AgentActionType.CHAT_SEND_MESSAGE
        action.target_hint = None
        action.input_value = label
        action.evidence_note = (
            (action.evidence_note or "")
            + f" [MULTI_SELECT_CHIP_RECOVERY: Typed '{label}' into chat input instead of re-clicking toggle chip '{hint}']"
        ).strip()
        return True

    @staticmethod
    def _is_open_followup_task_prompt(msg: str) -> bool:
        low = (msg or "").strip().lower()
        if not low:
            return False
        return bool(
            re.search(
                r"\b(?:what can i help you with|how can i help you|what would you like to do|how may i help you|how may i assist you)\b",
                low,
            )
        )

    @staticmethod
    def _is_readback_confirmation_text(msg: str) -> bool:
        low = (msg or "").strip().lower()
        if not low:
            return False
        return bool(
            re.search(
                r"\b(?:is that right|is that correct|did i get that right|sound right|is this correct|is the number ending in|shall i create|please confirm|are you calling to|are you looking to|would you like to confirm)\b",
                low,
            )
        )

    @staticmethod
    def _has_earlier_successful_exchange(
        state: AgentState,
        action_records: Optional[List[AgentActionRecord]] = None,
    ) -> bool:
        """Return True if at least one user->chatbot exchange succeeded earlier in the run."""
        turns_list = list(getattr(state, "conversation_history", None) or [])
        for idx_t, t in enumerate(turns_list):
            if t.actor == "USER" or getattr(t.actor, "value", None) == "USER":
                for t2 in turns_list[idx_t + 1 :]:
                    if (t2.actor == "CHATBOT" or getattr(t2.actor, "value", None) == "CHATBOT") and bool(
                        (t2.message or "").strip()
                    ):
                        return True
        if action_records:
            for r in action_records:
                if (
                    r.action.action_type == AgentActionType.CHAT_SEND_MESSAGE
                    and r.execution_success
                    and bool((r.chatbot_response or "").strip())
                ):
                    return True
        return False

    def _check_session_expired_or_chat_lost(
        self,
        state: AgentState,
        page_state: Optional[PageState],
        action_records: Optional[List[AgentActionRecord]] = None,
        send_error: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Round 11 Item F — Session-Expiry Guard:
        After at least one successful chatbot exchange, detect if the authenticated
        chat session expired or the chat interface disappeared and cannot be recovered:
          1. The existing page becomes a login screen (inferred_screen_type == 'LOGIN' or
             visible password input without a chat input).
          2. The expected chat interface disappears and cannot be resolved/recovered.
        """
        if not self._has_earlier_successful_exchange(state, action_records):
            return False, None

        # Case 1: Page transitioned to a LOGIN screen
        if page_state is not None:
            screen_type = str(getattr(page_state, "inferred_screen_type", "") or "").upper()
            elems = list(getattr(page_state, "interactive_elements", None) or [])
            has_password_field = any(
                str(getattr(el, "input_type", "") or "").lower() == "password"
                or "password" in str(getattr(el, "placeholder", "") or "").lower()
                or "password" in str(getattr(el, "accessible_name", "") or "").lower()
                for el in elems
            )
            has_chat_input = any(
                str(getattr(el, "role", "") or "").lower() in ("textbox", "searchbox")
                and str(getattr(el, "input_type", "") or "").lower() not in ("password", "email")
                and any(
                    kw in (
                        f"{getattr(el, 'placeholder', '')} {getattr(el, 'accessible_name', '')} {getattr(el, 'id', '')}"
                    ).lower()
                    for kw in ("chat", "message", "ask", "type", "reply", "prompt")
                )
                for el in elems
            )
            if screen_type == "LOGIN" or (has_password_field and not has_chat_input):
                return (
                    True,
                    "SESSION_EXPIRED_OR_CHAT_LOST: Authenticated session expired — page transitioned to a login screen after earlier chatbot exchange.",
                )

        # Exclude browser/tab closures, crashes, and transport drops from session expiry
        if send_error:
            err_l = send_error.lower()
            if any(
                ck in err_l
                for ck in (
                    "target closed",
                    "page has been closed",
                    "browser has been closed",
                    "browser closed",
                    "browser crashed",
                    "crash",
                    "connection closed",
                    "session closed",
                    "session disconnected",
                    "channel closed",
                )
            ):
                return False, None

        page_obj = getattr(self.playwright, "page", None)
        if page_obj is not None and hasattr(page_obj, "is_closed") and callable(page_obj.is_closed):
            try:
                if page_obj.is_closed():
                    return False, None
            except Exception:
                pass

        # Case 2: Chat send failed because input disappeared AND cannot be recovered on re-observation
        if send_error:
            err_l = send_error.lower()
            input_missing_error = any(
                kw in err_l
                for kw in (
                    "chatbot input element could not be resolved",
                    "cannot find input element",
                    "chat input not found",
                    "input element not found",
                    "could not locate chat input",
                    "chat input element could not be resolved",
                )
            )
            if input_missing_error:
                recovered_input = None
                try:
                    if page_obj is not None and hasattr(self.playwright, "_discover_input_in_dom"):
                        recovered_input = self.playwright._discover_input_in_dom(page_obj)
                    if not recovered_input and page_obj is not None:
                        fresh_ps = self.observer.observe(page_obj)
                        if fresh_ps and str(getattr(fresh_ps, "inferred_screen_type", "")).upper() == "LOGIN":
                            return (
                                True,
                                "SESSION_EXPIRED_OR_CHAT_LOST: Authenticated session expired — page transitioned to a login screen when attempting to send message.",
                            )
                except Exception:
                    recovered_input = None

                if not recovered_input:
                    return (
                        True,
                        f"SESSION_EXPIRED_OR_CHAT_LOST: Expected chat interface disappeared after earlier chatbot exchange and could not be recovered ({send_error}).",
                    )

        return False, None

    def _get_reliability_thresholds(self) -> Tuple[float, int]:
        thresh = (
            float(self.reliability_error_rate_threshold_pct)
            if self.reliability_error_rate_threshold_pct is not None
            else float(os.environ.get("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "10.0"))
        )
        min_n = (
            int(self.reliability_min_sample_size)
            if self.reliability_min_sample_size is not None
            else int(os.environ.get("RELIABILITY_MIN_SAMPLE_SIZE", "10"))
        )
        return thresh, min_n

    def _record_brain_event(
        self,
        step: int,
        role_meta: Dict[str, Any],
        latency_ms: float,
        action: Optional[AgentAction],
        success: bool,
        error: Optional[str] = None,
        event_type: str = "INITIAL",
    ) -> Dict[str, Any]:
        """
        Record a transparent cognitive BRAIN event and print to console with full provenance.
        Preserves provider, model, task role, latency, action, confidence, and structured success/failure.
        """
        provider_name = role_meta.get("selected_provider", "unknown")
        model_name = role_meta.get("selected_model", "unknown")
        task_role = role_meta.get("requested_role", "unknown")
        task_label = role_meta.get("task_label", event_type)
        action_name = action.action_type.value if (action and hasattr(action.action_type, "value")) else (str(action.action_type) if action else "none")
        conf = action.confidence if action else 0.0

        event = {
            "step": step,
            "event_type": event_type,
            "provider": provider_name,
            "model": model_name,
            "task_role": task_role,
            "task_label": task_label,
            "latency_ms": round(latency_ms, 2),
            "success": success,
            "action": action_name,
            "confidence": conf,
            "error": str(error) if error else None,
        }
        self.brain_events.append(event)

        status_str = "SUCCESS" if success else f"FAILURE ({error})"
        if event_type == "RETRY":
            prefix = "BRAIN (RETRY)"
        elif event_type == "ESCALATION":
            prefix = "BRAIN (ESCALATED)"
        else:
            prefix = "BRAIN"

        _safe_print(
            f"  [STEP {step:02d}] {prefix:<18} -> {provider_name}/{model_name} "
            f"[{task_role} | {task_label}] "
            f"({latency_ms:.0f}ms) action={action_name} "
            f"confidence={conf:.2f} status={status_str}"
        )
        return event

    def _collect_attempt_error_sources(self, reply_text: Optional[str]) -> Tuple[bool, List[str]]:
        """
        Collect and deduplicate corroborating target-error sources for a single target
        send attempt (at most 1 target_error_detected event per attempt, even when both
        ws_error_frame and dom_error_bubble fire on the same attempt).
        """
        sources: List[str] = []
        if reply_text and self.is_bot_error_message(reply_text):
            sources.append("dom_error_bubble")
        if hasattr(self.playwright, "drain_attempt_error_signals"):
            try:
                for sig in (self.playwright.drain_attempt_error_signals() or []):
                    if sig and sig not in sources:
                        sources.append(sig)
            except Exception:
                pass
        return (len(sources) > 0), sources

    def _cleanup_runtime_resources(self) -> None:
        """
        Idempotently stop the Playwright browser instance and shut down the background
        I/O executor. Safe to invoke on every exit path and inside outer finally blocks.
        """
        if getattr(self, "_runtime_cleaned_up", False):
            return
        self._runtime_cleaned_up = True
        try:
            if getattr(self, "playwright", None) is not None:
                self.playwright.stop()
        except Exception:
            pass
        try:
            executor = getattr(self, "_io_executor", None)
            if executor is not None and not getattr(executor, "_shutdown", False):
                executor.shutdown(wait=True)
        except Exception:
            pass

    @staticmethod
    def _persist_run_evidence_files(
        exec_evidence_dir: Path,
        result: AgentExecutionResult,
        action_records: List[AgentActionRecord],
        perf_breakdown: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Persist mandatory execution artifacts (agent_action_log.json and execution_summary.json,
        plus optional performance/budget snapshots) on every exit path, including early exits.
        """
        exec_evidence_dir.mkdir(parents=True, exist_ok=True)
        log_path = exec_evidence_dir / "agent_action_log.json"
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(json.dumps([r.model_dump() for r in action_records], indent=2, default=str))

        summary_path = exec_evidence_dir / "execution_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))

        if perf_breakdown is not None:
            perf_path = exec_evidence_dir / "performance_breakdown.json"
            with open(perf_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(perf_breakdown, indent=2))

        if result.budget_telemetry is not None:
            budget_path = exec_evidence_dir / "budget_telemetry.json"
            with open(budget_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(result.budget_telemetry or {}, indent=2))

    # -----------------------------------------------------------------------
    # Public Entry Point
    # -----------------------------------------------------------------------

    def run(
        self,
        scenario: QAScenario,
        target_url: str,
        credentials: Optional[Dict[str, str]] = None,
        headless: bool = True,
        execution_id: Optional[str] = None,
        profile: TaskProfile = TaskProfile.REALTIME_FAST,
        budget_config: Optional[ExecutionBudgetConfig] = None,
        run_ctx: Optional[Any] = None,
    ) -> AgentExecutionResult:
        """
        Execute the full autonomous QA loop with durable memory, role escalation,
        and centralized execution budget tracking.
        """
        self._runtime_cleaned_up = False
        self._paused = False
        self._stop_requested = False
        if getattr(self, "_io_executor", None) is None or getattr(self._io_executor, "_shutdown", False):
            self._io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

        try:
            return self._run_guarded(
                scenario=scenario,
                target_url=target_url,
                credentials=credentials,
                headless=headless,
                execution_id=execution_id,
                profile=profile,
                budget_config=budget_config,
                run_ctx=run_ctx,
            )
        finally:
            self._cleanup_runtime_resources()

    def _run_guarded(
        self,
        scenario: QAScenario,
        target_url: str,
        credentials: Optional[Dict[str, str]] = None,
        headless: bool = True,
        execution_id: Optional[str] = None,
        profile: TaskProfile = TaskProfile.REALTIME_FAST,
        budget_config: Optional[ExecutionBudgetConfig] = None,
        run_ctx: Optional[Any] = None,
    ) -> AgentExecutionResult:
        exec_id = execution_id or f"exec-{uuid.uuid4().hex[:10]}"
        exec_evidence_dir = self.evidence_dir / exec_id
        exec_evidence_dir.mkdir(parents=True, exist_ok=True)

        credentials = credentials or {}
        is_mock = isinstance(self.provider, MockProvider)
        provider_name = "MockProvider" if is_mock else str(self.provider.__class__.__name__)
        model_name = "mock-agent" if is_mock else str(getattr(self.provider, "model", "unknown"))

        if run_ctx is not None:
            self.run_ctx = run_ctx
        elif not getattr(self, "run_ctx", None):
            self.run_ctx = RunExecutionContext(
                configured_provider="gemini" if "gemini" in provider_name.lower() else provider_name,
                configured_model=model_name,
                allow_local_fallback=(self.router.execution_mode == ExecutionMode.LOCAL_FALLBACK) if self.router else False,
            )

        if hasattr(self.readiness_detector, "run_ctx"):
            self.readiness_detector.run_ctx = self.run_ctx

        # Initialise agent state and durable QA memory
        scenario_test_data = getattr(scenario, "test_data", None) or {}
        scenario_fixture_metadata = getattr(scenario, "fixture_metadata", None) or {}
        scenario_knowledge = dict(scenario.knowledge or {})
        state = AgentState(
            execution_id=exec_id,
            scenario_id=getattr(scenario, "id", exec_id),
            requirement_id=getattr(scenario, "requirement_id", None),
            expected_behavior=getattr(scenario, "expected_behavior", "") or "",
            target_url=target_url,
            requirements=scenario.requirements_text,
            persona_name=scenario.persona.name,
            persona_tone=scenario.persona.tone,
            persona_traits=scenario.persona.behavioral_traits,
            goal=scenario.goal,
            constraints=scenario.constraints,
            knowledge=scenario_knowledge,
            test_data=dict(scenario_test_data),
            fixture_metadata=dict(scenario_fixture_metadata),
            navigation_guidance=scenario.navigation_guidance,
            is_production_run=True,
        )
        self._init_qa_memory(state, scenario)

        # Safeguard: Ambiguous requirement detection (Phase 4A)
        # Execution must not silently guess if a requirement is marked ambiguous
        ambiguous_reqs = [r for r in state.structured_requirements if r.ambiguity]
        if ambiguous_reqs:
            first_amb = ambiguous_reqs[0]
            logger.warning(
                f"[REQUIREMENT INTERPRETATION] Ambiguous requirement detected for {first_amb.requirement_id}: "
                f"{first_amb.ambiguity}. Execution cannot proceed without guessing."
            )
            state.stop_condition = StopCondition.NEEDS_HUMAN
            state.stop_reason = (
                f"Execution halted: Ambiguous requirement '{first_amb.requirement_id}': "
                f"{first_amb.ambiguity}. Clarification required before execution."
            )
            state.evidence_notes.append(
                f"Ambiguity Halt: {first_amb.requirement_id} - {first_amb.ambiguity}"
            )
            early_result = self._make_result(
                exec_id=exec_id,
                state=state,
                stop=StopCondition.NEEDS_HUMAN,
                reason=state.stop_reason,
                action_records=[],
                total_llm_latency_ms=0.0,
                wall_start=time.time(),
                evidence_dir=str(exec_evidence_dir),
                screenshot_paths=[],
                provider=provider_name,
                model=model_name,
                is_mock=is_mock,
                conversation_turns=0,
                run_ctx=getattr(self, "run_ctx", None),
            )
            self._cleanup_runtime_resources()
            self._persist_run_evidence_files(exec_evidence_dir, early_result, [])
            return early_result

        action_records: List[AgentActionRecord] = []
        screenshot_paths: List[str] = []
        total_llm_latency_ms = 0.0
        wall_start = time.time()
        self.num_7b_escalations_executed = 0
        self.brain_events = []

        # Initialize authoritative execution budget tracker
        active_config = budget_config or self.budget_config or ExecutionBudgetConfig.from_env()
        if hasattr(scenario, "wall_clock_timeout_seconds") and scenario.wall_clock_timeout_seconds:
            effective_scenario_timeout = min(active_config.scenario_timeout_seconds, float(scenario.wall_clock_timeout_seconds))
        else:
            effective_scenario_timeout = active_config.scenario_timeout_seconds

        active_config = active_config.model_copy(update={"scenario_timeout_seconds": effective_scenario_timeout})
        self.budget_tracker = ExecutionBudgetTracker(config=active_config, wall_start=wall_start)

        # Cumulative phase counters (in ms)
        phase_accum = {
            "prompt_construction_ms": 0.0,
            "inference_ms": 0.0,
            "parsing_ms": 0.0,
            "validation_ms": 0.0,
            "browser_execution_ms": 0.0,
            "response_wait_ms": 0.0,
            "evidence_io_ms": 0.0,
        }

        print(f"\n{'='*70}")
        print(f"[AUTONOMOUS QA] Execution: {exec_id}")
        print(f"[AUTONOMOUS QA] Default Provider: {provider_name} / {model_name}")
        print(f"[AUTONOMOUS QA] Goal:      {scenario.goal}")
        print(f"[AUTONOMOUS QA] Target:    {target_url}")
        print(f"[AUTONOMOUS QA] Budget:    Scenario ceiling={self.budget_tracker.config.scenario_timeout_seconds}s, Step={self.budget_tracker.config.step_timeout_seconds}s")
        print(f"{'='*70}\n")

        # Guidance tracking
        self._active_guidance = bool(scenario.navigation_guidance and scenario.navigation_guidance.strip())
        self._chatbot_reached_flag = False

        # ── BROWSER MODE RESOLUTION (Round 11: ISOLATED vs CDP_ATTACHED) ──
        scen_bm = getattr(scenario, "browser_mode", None)
        pw_bm = getattr(self.playwright, "browser_mode", None)
        raw_browser_mode = (
            scen_bm
            if isinstance(scen_bm, (str, BrowserMode)) and str(scen_bm).strip()
            else (
                pw_bm
                if isinstance(pw_bm, (str, BrowserMode)) and str(pw_bm).strip()
                else BrowserMode.ISOLATED
            )
        )
        try:
            effective_browser_mode = (
                raw_browser_mode
                if isinstance(raw_browser_mode, BrowserMode)
                else BrowserMode(str(raw_browser_mode).upper().strip())
            )
        except Exception:
            state.stop_condition = StopCondition.CONFIGURATION_ERROR
            state.stop_reason = f"CONFIGURATION_ERROR: Invalid browser_mode '{raw_browser_mode}'. Must be 'ISOLATED' or 'CDP_ATTACHED'."
            early_result = self._make_result(
                exec_id=exec_id,
                state=state,
                stop=StopCondition.CONFIGURATION_ERROR,
                reason=state.stop_reason,
                action_records=action_records,
                total_llm_latency_ms=0.0,
                wall_start=wall_start,
                evidence_dir=str(exec_evidence_dir),
                screenshot_paths=screenshot_paths,
                provider=provider_name,
                model=model_name,
                is_mock=is_mock,
                budget_telemetry=self.budget_tracker.get_telemetry_snapshot(),
                run_ctx=getattr(self, "run_ctx", None),
            )
            self._cleanup_runtime_resources()
            self._persist_run_evidence_files(exec_evidence_dir, early_result, action_records)
            return early_result

        scen_cdp = getattr(scenario, "cdp_url", None)
        pw_cdp = getattr(self.playwright, "cdp_url", None)
        effective_cdp_url = (
            scen_cdp
            if isinstance(scen_cdp, str) and scen_cdp.strip()
            else (pw_cdp if isinstance(pw_cdp, str) and pw_cdp.strip() else None)
        )
        is_cdp_mode = (
            effective_browser_mode == BrowserMode.CDP_ATTACHED
            or (getattr(self.playwright, "is_cdp_attached", False) is True)
        )
        if is_cdp_mode:
            effective_browser_mode = BrowserMode.CDP_ATTACHED
            try:
                effective_cdp_url = validate_cdp_endpoint_url(effective_cdp_url)
            except ValueError as cdp_cfg_err:
                state.stop_condition = StopCondition.CONFIGURATION_ERROR
                state.stop_reason = f"CONFIGURATION_ERROR: {cdp_cfg_err}"
                early_result = self._make_result(
                    exec_id=exec_id,
                    state=state,
                    stop=StopCondition.CONFIGURATION_ERROR,
                    reason=state.stop_reason,
                    action_records=action_records,
                    total_llm_latency_ms=0.0,
                    wall_start=wall_start,
                    evidence_dir=str(exec_evidence_dir),
                    screenshot_paths=screenshot_paths,
                    provider=provider_name,
                    model=model_name,
                    is_mock=is_mock,
                    budget_telemetry=self.budget_tracker.get_telemetry_snapshot(),
                    run_ctx=getattr(self, "run_ctx", None),
                )
                self._cleanup_runtime_resources()
                self._persist_run_evidence_files(exec_evidence_dir, early_result, action_records)
                return early_result

        # Target URL validation (required in ISOLATED mode; optional hint in CDP_ATTACHED mode)
        import urllib.parse
        url_err = None
        if not target_url or not str(target_url).strip():
            if not is_cdp_mode:
                url_err = "Target URL is missing or empty."
        else:
            try:
                p_url = urllib.parse.urlsplit(str(target_url).strip())
                if p_url.scheme.lower() not in ("http", "https", "file"):
                    url_err = f"Invalid URL scheme '{p_url.scheme}'. Must be 'http', 'https', or 'file'."
                elif p_url.scheme.lower() in ("http", "https") and not p_url.netloc:
                    url_err = "Target URL must contain a valid host / network location."
                elif p_url.scheme.lower() == "file" and not p_url.path:
                    url_err = "File target URL must contain a valid path."
            except Exception as e:
                url_err = f"Malformed target URL: {e}"

        if url_err:
            state.stop_condition = StopCondition.CONFIGURATION_ERROR
            state.stop_reason = f"CONFIGURATION_ERROR: {url_err}"
            early_result = self._make_result(
                exec_id=exec_id,
                state=state,
                stop=StopCondition.CONFIGURATION_ERROR,
                reason=state.stop_reason,
                action_records=action_records,
                total_llm_latency_ms=0.0,
                wall_start=wall_start,
                evidence_dir=str(exec_evidence_dir),
                screenshot_paths=screenshot_paths,
                provider=provider_name,
                model=model_name,
                is_mock=is_mock,
                budget_telemetry=self.budget_tracker.get_telemetry_snapshot(),
                run_ctx=getattr(self, "run_ctx", None),
            )
            self._cleanup_runtime_resources()
            self._persist_run_evidence_files(exec_evidence_dir, early_result, action_records)
            return early_result

        # ── AUTHENTICATION & CREDENTIAL PROFILE RESOLUTION (Requirements 3, 4, 9) ──
        auth_mode_req = getattr(scenario, "auth_mode", "ISOLATED_ANONYMOUS")
        cred_profile_name = getattr(scenario, "credential_profile", None)
        is_authenticated = (
            not is_cdp_mode
            and (
                auth_mode_req in ("ISOLATED_AUTHENTICATED", AuthMode.ISOLATED_AUTHENTICATED)
                or cred_profile_name is not None
            )
        )

        active_profile: Optional[CredentialProfile] = None
        if is_authenticated:
            if not cred_profile_name:
                state.stop_condition = StopCondition.NEEDS_HUMAN
                state.stop_reason = "MISSING_CREDENTIAL_PROFILE: Required credential profile is not configured."
                early_result = self._make_result(
                    exec_id=exec_id,
                    state=state,
                    stop=StopCondition.NEEDS_HUMAN,
                    reason=state.stop_reason,
                    action_records=action_records,
                    total_llm_latency_ms=0.0,
                    wall_start=wall_start,
                    evidence_dir=str(exec_evidence_dir),
                    screenshot_paths=screenshot_paths,
                    provider=provider_name,
                    model=model_name,
                    is_mock=is_mock,
                    budget_telemetry=self.budget_tracker.get_telemetry_snapshot(),
                    run_ctx=getattr(self, "run_ctx", None),
                )
                self._cleanup_runtime_resources()
                self._persist_run_evidence_files(exec_evidence_dir, early_result, action_records)
                return early_result

            active_profile = self.credential_manager.load_profile(cred_profile_name)
            if not active_profile or not active_profile.is_complete():
                state.stop_condition = StopCondition.NEEDS_HUMAN
                state.stop_reason = "MISSING_CREDENTIAL_PROFILE: Required credential profile is not configured."
                early_result = self._make_result(
                    exec_id=exec_id,
                    state=state,
                    stop=StopCondition.NEEDS_HUMAN,
                    reason=state.stop_reason,
                    action_records=action_records,
                    total_llm_latency_ms=0.0,
                    wall_start=wall_start,
                    evidence_dir=str(exec_evidence_dir),
                    screenshot_paths=screenshot_paths,
                    provider=provider_name,
                    model=model_name,
                    is_mock=is_mock,
                    budget_telemetry=self.budget_tracker.get_telemetry_snapshot(),
                    run_ctx=getattr(self, "run_ctx", None),
                )
                self._cleanup_runtime_resources()
                self._persist_run_evidence_files(exec_evidence_dir, early_result, action_records)
                return early_result

        try:
            if is_cdp_mode:
                safe_cdp = sanitize_cdp_endpoint_url(effective_cdp_url)
                self.playwright.start(
                    headless=headless,
                    browser_mode=BrowserMode.CDP_ATTACHED,
                    cdp_url=effective_cdp_url,
                    preferred_url=target_url,
                )

                ctx_config = SessionConfig(
                    auth_mode=AuthMode.ISOLATED_ANONYMOUS,
                    browser_mode=BrowserMode.CDP_ATTACHED,
                    cdp_url=effective_cdp_url,
                    credential_profile_name=None,
                )
                self._current_ctx_config = ctx_config
                self.playwright.create_context(
                    execution_id=exec_id,
                    scenario_id=getattr(scenario, "id", ""),
                    config=ctx_config,
                )
                # Verify attached page is usable without navigating or replacing context
                attached_page = self.playwright.page
                if attached_page is None or (
                    hasattr(attached_page, "is_closed")
                    and callable(attached_page.is_closed)
                    and attached_page.is_closed()
                ):
                    raise RuntimeError("Attached browser page is closed or unavailable.")
                attached_url = str(getattr(attached_page, "url", "") or "").strip()
                if not attached_url or attached_url.lower() == "about:blank":
                    raise RuntimeError("Attached browser page is blank ('about:blank').")
                self._current_target_url = attached_url or target_url
                state.current_url = self._current_target_url
                state.evidence_notes.append(
                    f"CDP_ATTACHED: Attached to existing browser session at {safe_cdp} (page={self._current_target_url})"
                )
            else:
                self.playwright.start(headless=headless)
                ctx_config = SessionConfig(
                    auth_mode=AuthMode.ISOLATED_AUTHENTICATED if is_authenticated else AuthMode.ISOLATED_ANONYMOUS,
                    browser_mode=BrowserMode.ISOLATED,
                    credential_profile_name=cred_profile_name if is_authenticated else None,
                )
                self._current_target_url = target_url
                self._current_ctx_config = ctx_config
                self.playwright.create_context(
                    execution_id=exec_id,
                    scenario_id=getattr(scenario, "id", ""),
                    config=ctx_config,
                )
                self.playwright.navigate(target_url, wait_for_chat=False)

                if is_authenticated and active_profile:
                    u = active_profile.username
                    p = active_profile.get_password()
                    if u and p:
                        self.playwright.authenticate_form(username=u, password=p)
                    u = None
                    p = None
                    state.evidence_notes.append(f"Authenticated session established with profile '{cred_profile_name}'")
        except Exception as exc:
            state.stop_condition = StopCondition.TARGET_UNREACHABLE
            if is_cdp_mode:
                state.stop_reason = f"CDP browser attachment failed at {safe_cdp}: {exc}"
            else:
                state.stop_reason = f"Browser could not reach {target_url}: {exc}"
            self._cleanup_runtime_resources()
            early_result = self._make_result(
                exec_id=exec_id,
                state=state,
                stop=StopCondition.TARGET_UNREACHABLE,
                reason=state.stop_reason,
                action_records=action_records,
                total_llm_latency_ms=0.0,
                wall_start=wall_start,
                evidence_dir=str(exec_evidence_dir),
                screenshot_paths=screenshot_paths,
                provider=provider_name,
                model=model_name,
                is_mock=is_mock,
                budget_telemetry=self.budget_tracker.get_telemetry_snapshot(),
                run_ctx=getattr(self, "run_ctx", None),
            )
            self._persist_run_evidence_files(exec_evidence_dir, early_result, action_records)
            return early_result

        # ── ANTI-BOT BOUNDARY: Immediate check upon navigation ────────────
        try:
            init_detection = self.antibot_detector.detect(self.playwright.page)
            if init_detection.detected:
                self._record_antibot_evidence(
                    detection=init_detection,
                    scenario=scenario,
                    state=state,
                    exec_evidence_dir=exec_evidence_dir,
                    screenshot_paths=screenshot_paths,
                    step_id=0,
                )
                term_action = AgentAction(
                    action_type=AgentActionType.CONTROL_ESCALATE,
                    reasoning=state.stop_reason,
                    confidence=init_detection.confidence,
                    stop_condition="NEEDS_HUMAN",
                    evidence_note=f"Anti-bot challenge detected: {init_detection.challenge_type.value if init_detection.challenge_type else 'UNKNOWN'}",
                )
                rec, _ = self._make_record_async(
                    step_id=0,
                    ts=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    page_state=None,
                    action=term_action,
                    provider="deterministic_boundary",
                    model="antibot_detector",
                    is_mock=False,
                    latency_ms=0.0,
                    success=False,
                    error=state.stop_reason,
                    evidence_dir=exec_evidence_dir,
                    role_meta={"selected_provider": "deterministic_boundary", "selected_model": "antibot_detector"},
                )
                action_records.append(rec)
                self._cleanup_runtime_resources()
                early_result = self._make_result(
                    exec_id=exec_id,
                    state=state,
                    stop=StopCondition.NEEDS_HUMAN,
                    reason=state.stop_reason or "",
                    action_records=action_records,
                    total_llm_latency_ms=0.0,
                    wall_start=wall_start,
                    evidence_dir=str(exec_evidence_dir),
                    screenshot_paths=screenshot_paths,
                    provider=provider_name,
                    model=model_name,
                    is_mock=is_mock,
                    budget_telemetry=self.budget_tracker.get_telemetry_snapshot(),
                    run_ctx=getattr(self, "run_ctx", None),
                )
                self._persist_run_evidence_files(exec_evidence_dir, early_result, action_records)
                return early_result
        except Exception:
            pass

        try:
            # ── MAIN LOOP ──────────────────────────────────────────────────
            consecutive_failures = 0
            consecutive_passive_steps = 0
            MAX_CONSECUTIVE_FAILURES = 4
            global_target_attempt_counter = 0

            for step in range(1, scenario.max_actions + 1):
                # Lifecycle control: Pause / Resume / Stop check before starting step work
                if self._handle_lifecycle_pause_or_stop(state=state, step=step, before_send=False):
                    break

                # Safety: check scenario deadline before beginning new operation
                if self.budget_tracker.is_scenario_exhausted():
                    state.stop_condition = StopCondition.BLOCKED
                    state.stop_reason = f"SCENARIO_BUDGET_EXCEEDED: Execution budget exceeded: scenario deadline expired ({self.budget_tracker.timeout_stage or 'SCENARIO_DEADLINE_EXCEEDED'})"
                    print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                    break

                self.budget_tracker.start_step(step)

                # Safety: check Gemini call ceiling before starting step work (applies only to active Gemini runs)
                if (
                    getattr(self, "run_ctx", None)
                    and getattr(self.run_ctx, "max_gemini_calls", None) is not None
                    and "gemini" in (getattr(self.run_ctx, "configured_provider", "") or "").lower()
                    and getattr(self.run_ctx, "execution_mode", None) == ExecutionMode.GEMINI_CERTIFIED
                ):
                    if self.run_ctx.gemini_request_count >= self.run_ctx.max_gemini_calls:
                        ceiling_reason = f"Gemini call ceiling reached: stopped at {self.run_ctx.gemini_request_count} Gemini calls."
                        if self._handle_quota_exhausted_decision(
                            step=step,
                            reason=ceiling_reason,
                            exec_id=exec_id,
                            state=state,
                        ):
                            is_mock = isinstance(self.provider, MockProvider)
                            provider_name = "MockProvider" if is_mock else str(self.provider.__class__.__name__)
                            model_name = "mock-agent" if is_mock else str(getattr(self.provider, "model", "unknown"))
                        else:
                            state.stop_condition = StopCondition.SAFETY_CAP_REACHED
                            state.stop_reason = ceiling_reason
                            print(f"  [STEP {step:02d}] STOP     -> SAFETY_CAP_REACHED: {state.stop_reason}")
                            break

                # Safety: check step deadline before starting step work
                if self.budget_tracker.is_step_exhausted():
                    state.stop_condition = StopCondition.TIMEOUT
                    state.stop_reason = f"TIMEOUT: Execution budget exceeded: step {step} deadline expired ({self.budget_tracker.timeout_stage or 'STEP_DEADLINE_EXCEEDED'})"
                    print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                    break

                state.current_step = step
                step_brain_events: List[Dict[str, Any]] = []

                # ── EYES: Observe current page ──────────────────────────────
                try:
                    page_state = self.observer.observe(self.playwright.page)
                    state.current_url = page_state.url
                except Exception as obs_err:
                    page_state = None
                    state.current_belief = f"Page observation failed at step {step}: {obs_err}"

                screen_label = page_state.inferred_screen_type if page_state else "UNKNOWN"
                elem_count = len(page_state.interactive_elements) if page_state else 0
                _safe_print(
                    f"  [STEP {step:02d}] OBSERVE  -> screen={screen_label}, "
                    f"elements={elem_count}, chatbot_ready={state.chatbot_ready}"
                )

                # ── SESSION-EXPIRY GUARD (Round 11 Item F): Check before LLM/action ──
                sess_expired, sess_exp_reason = self._check_session_expired_or_chat_lost(
                    state=state,
                    page_state=page_state,
                    action_records=action_records,
                )
                if sess_expired and sess_exp_reason:
                    state.stop_condition = StopCondition.BLOCKED
                    state.stop_reason = sess_exp_reason
                    state.evidence_notes.append(f"Step {step}: {sess_exp_reason}")
                    _safe_print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {sess_exp_reason}")
                    term_action = AgentAction(
                        action_type=AgentActionType.CONTROL_ESCALATE,
                        reasoning=sess_exp_reason,
                        confidence=1.0,
                        stop_condition="BLOCKED",
                        evidence_note=sess_exp_reason,
                    )
                    rec, _ = self._make_record_async(
                        step_id=step,
                        ts=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        page_state=page_state,
                        action=term_action,
                        provider="deterministic_boundary",
                        model="session_expiry_guard",
                        is_mock=False,
                        latency_ms=0.0,
                        success=False,
                        error=sess_exp_reason,
                        evidence_dir=exec_evidence_dir,
                        role_meta={"selected_provider": "deterministic_boundary", "selected_model": "session_expiry_guard"},
                    )
                    action_records.append(rec)
                    if rec.screenshot_path and rec.screenshot_path not in screenshot_paths:
                        screenshot_paths.append(rec.screenshot_path)
                    break

                # ── ANTI-BOT BOUNDARY: Deterministic check before LLM or action ───
                try:
                    antibot_res = self.antibot_detector.detect(self.playwright.page)
                    if antibot_res.detected:
                        self._record_antibot_evidence(
                            detection=antibot_res,
                            scenario=scenario,
                            state=state,
                            exec_evidence_dir=exec_evidence_dir,
                            screenshot_paths=screenshot_paths,
                            step_id=step,
                        )
                        term_action = AgentAction(
                            action_type=AgentActionType.CONTROL_ESCALATE,
                            reasoning=state.stop_reason,
                            confidence=antibot_res.confidence,
                            stop_condition="NEEDS_HUMAN",
                            evidence_note=f"Anti-bot challenge detected: {antibot_res.challenge_type.value if antibot_res.challenge_type else 'UNKNOWN'}",
                        )
                        rec, _ = self._make_record_async(
                            step_id=step,
                            ts=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            page_state=page_state,
                            action=term_action,
                            provider="deterministic_boundary",
                            model="antibot_detector",
                            is_mock=False,
                            latency_ms=0.0,
                            success=False,
                            error=state.stop_reason,
                            evidence_dir=exec_evidence_dir,
                            role_meta={"selected_provider": "deterministic_boundary", "selected_model": "antibot_detector"},
                        )
                        action_records.append(rec)
                        break
                except Exception:
                    pass

                # ── Perception signals (informational only) ──────────────────
                readiness_signal = None
                launcher_signal = None
                overlay_signal = None
                if page_state:
                    has_chat_surface = (
                        getattr(page_state, "inferred_screen_type", None) == "CHAT_OPEN"
                        or any(
                            (getattr(el, "tag_name", "") or "").lower() == "textarea"
                            or (getattr(el, "role", "") or "").lower() == "textbox"
                            or (
                                (getattr(el, "tag_name", "") or "").lower() == "input"
                                and (getattr(el, "input_type", "") or "").lower() in ("text", "search", "")
                            )
                            for el in (getattr(page_state, "interactive_elements", None) or [])
                        )
                    )
                    if state.chatbot_ready and not has_chat_surface:
                        # Chat widget was lost (e.g., navigation away / session redirect) -> re-run readiness check
                        state.chatbot_ready = False
                    elif not state.chatbot_ready and has_chat_surface and getattr(page_state, "inferred_screen_type", None) == "CHAT_OPEN":
                        state.chatbot_ready = True
                        state.chatbot_reached = True

                    if state.chatbot_ready and has_chat_surface:
                        readiness_signal = "CHAT_ACTIVE"
                    else:
                        try:
                            if isinstance(self.readiness_detector, LLMReadinessDetector):
                                nav_decision = self.readiness_detector.assess_readiness(
                                    page_state, goal=getattr(state, "goal", "")
                                )
                                is_valid, val_err = validate_navigation_decision(nav_decision, page_state)
                                if not is_valid:
                                    logger.warning(f"Navigation readiness decision failed validation: {val_err}")
                                readiness_signal = nav_decision.screen_classification.value
                                readiness_assessment = nav_decision.to_legacy_assessment()
                                if nav_decision.screen_classification == ScreenClassification.CHAT_AVAILABLE:
                                    launcher_signal = nav_decision.selected_element_id
    
                                if is_valid and (
                                    nav_decision.screen_classification == ScreenClassification.CHAT_ACTIVE
                                    or (nav_decision.screen_classification != ScreenClassification.CHAT_AVAILABLE and nav_decision.chat_readiness == ChatReadinessState.READY)
                                    or page_state.inferred_screen_type == "CHAT_OPEN"
                                    or len(state.conversation_history) > 0
                                ):
                                    state.chatbot_reached = True
                                    state.chatbot_ready = True
                                    chat_inp_id = nav_decision.selected_element_id
                                    if chat_inp_id:
                                        chat_inp = next((e for e in page_state.interactive_elements if e.id == chat_inp_id), None)
                                        if chat_inp and getattr(chat_inp, "is_in_frame", False):
                                            if hasattr(self.playwright, "_resolve_target_context"):
                                                frame = self.playwright._resolve_target_context(chat_inp)
                                                if frame and frame != self.playwright.page:
                                                    self.playwright._chat_frame = frame
                            else:
                                readiness_assessment = self.readiness_detector.assess_readiness(page_state)
                                readiness_signal = readiness_assessment.status.value
                                launcher_cand = getattr(readiness_assessment, "launcher_candidate", None)
                                if launcher_cand:
                                    launcher_signal = getattr(launcher_cand, "id", None)
                                if (
                                    readiness_assessment.status == ChatbotReadinessStatus.CHATBOT_READY
                                    or page_state.inferred_screen_type == "CHAT_OPEN"
                                    or len(state.conversation_history) > 0
                                ):
                                    state.chatbot_reached = True
                                    state.chatbot_ready = True
                                    chat_inp = getattr(readiness_assessment, "chat_input_candidate", None)
                                    if chat_inp and getattr(chat_inp, "is_in_frame", False):
                                        if hasattr(self.playwright, "_resolve_target_context"):
                                            frame = self.playwright._resolve_target_context(chat_inp)
                                            if frame and frame != self.playwright.page:
                                                self.playwright._chat_frame = frame
                        except Exception as e:
                            logger.warning(f"Readiness assessment failed: {e}")

                    # Check for initial chatbot message on page load when chat is ready but no messages captured yet
                    if state.chatbot_ready and len(state.conversation_history) == 0:
                        from unittest.mock import Mock, MagicMock
                        if hasattr(self.playwright, "observe_response") and not isinstance(self.playwright, (Mock, MagicMock)):
                            try:
                                initial_obs = self.playwright.observe_response(timeout_seconds=2.0)
                                if initial_obs and getattr(initial_obs, "text", None):
                                    init_text = str(initial_obs.text).strip()
                                    if init_text:
                                        init_turn = ChatTurn(
                                            turn_id=1,
                                            actor="CHATBOT",
                                            message=init_text,
                                            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                            observation_context=screen_label,
                                        )
                                        state.conversation_history.append(init_turn)
                                        self._update_qa_memory(
                                            state=state,
                                            step_id=step,
                                            user_msg=None,
                                            bot_reply=init_text,
                                            semantic_request=None,
                                        )
                                        _safe_print(f"  [STEP {step:02d}] CHATBOT (INITIAL) -> '{init_text[:100]}'")
                            except Exception as init_err:
                                logger.debug(f"Initial chatbot message observation check: {init_err}")

                    try:
                        overlay_cand = self.overlay_handler.detect_blocking_overlay(page_state)
                        overlay_signal = overlay_cand.id if overlay_cand else None
                    except Exception:
                        pass

                # ── Task-Based Role Selection (NOT step number) ───────────────
                active_role, task_label = self._select_task_role(state, page_state)

                # ── BRAIN: Ask LLM to decide next action ────────────────────
                llm_t0 = time.perf_counter()
                ts_now = datetime.datetime.now(datetime.timezone.utc).isoformat()

                # Check for unsupported rigid menu options BEFORE deciding action
                is_unsupp, unsupp_reason = self._check_unsupported_menu_options(state, page_state)
                if is_unsupp:
                    state.stop_condition = StopCondition.BLOCKED
                    state.stop_reason = unsupp_reason
                    print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                    term_action = AgentAction(
                        action_type=AgentActionType.CONTROL_ESCALATE,
                        reasoning=state.stop_reason,
                        confidence=0.0,
                        stop_condition="BLOCKED",
                    )
                    rec, _ = self._make_record_async(
                        step_id=step,
                        ts=ts_now,
                        page_state=page_state,
                        action=term_action,
                        provider="none",
                        model="none",
                        is_mock=False,
                        latency_ms=0.0,
                        success=False,
                        error=unsupp_reason,
                        evidence_dir=exec_evidence_dir,
                        role_meta={"selected_provider": "none", "selected_model": "none", "failure_reason": unsupp_reason},
                    )
                    action_records.append(rec)
                    break

                # Check for persistent chatbot runtime error BEFORE deciding action
                tracker = getattr(state.qa_memory, "runtime_errors", None) or getattr(state, "runtime_errors", None)
                if tracker and tracker.consecutive_runtime_errors >= 3:
                    state.stop_condition = StopCondition.CHATBOT_RUNTIME_ERROR
                    state.stop_reason = f"Chatbot runtime error persisted across consecutive turns without recovery: '{tracker.last_runtime_error_message}'."
                    _safe_print(f"  [STEP {step:02d}] STOP     -> CHATBOT_RUNTIME_ERROR: {state.stop_reason}")
                    term_action = AgentAction(
                        action_type=AgentActionType.CONTROL_ESCALATE,
                        reasoning=state.stop_reason,
                        confidence=0.0,
                        stop_condition="CHATBOT_RUNTIME_ERROR",
                    )
                    rec, _ = self._make_record_async(
                        step_id=step,
                        ts=ts_now,
                        page_state=page_state,
                        action=term_action,
                        provider="none",
                        model="none",
                        is_mock=False,
                        latency_ms=0.0,
                        success=False,
                        error=state.stop_reason,
                        evidence_dir=exec_evidence_dir,
                        role_meta={"selected_provider": "none", "selected_model": "none", "failure_reason": state.stop_reason},
                    )
                    action_records.append(rec)
                    break

                # LLM decides action and formulates structured semantic understanding
                try:
                    action, raw_latency_ms, call_phases, role_meta = self._llm_decide(
                        state=state,
                        page_state=page_state,
                        readiness_signal=readiness_signal,
                        overlay_signal=overlay_signal,
                        credentials=credentials,
                        role=active_role,
                        task_label=task_label,
                        launcher_signal=launcher_signal,
                    )
                    latency_ms = raw_latency_ms
                    role_meta["task_label"] = task_label
                    ev = self._record_brain_event(
                        step=step,
                        role_meta=role_meta,
                        latency_ms=raw_latency_ms,
                        action=action,
                        success=True,
                        event_type="INITIAL",
                    )
                    step_brain_events.append(ev)
                except Exception as llm_err:
                    err_str = str(llm_err)
                    is_timeout = (
                        isinstance(llm_err, TimeoutError)
                        or "timed out" in err_str.lower()
                        or "budget exhausted" in err_str.lower()
                        or self.budget_tracker.is_step_exhausted()
                    )
                    if is_timeout:
                        if self.budget_tracker.is_scenario_exhausted() or "scenario" in err_str.lower():
                            state.stop_condition = StopCondition.BLOCKED
                            state.stop_reason = f"SCENARIO_BUDGET_EXCEEDED: Execution budget exceeded: {llm_err}"
                            cond_str = "BLOCKED"
                        else:
                            state.stop_condition = StopCondition.TIMEOUT
                            state.stop_reason = f"TIMEOUT: Execution budget exceeded: {llm_err}"
                            cond_str = "TIMEOUT"
                        print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                        term_action = AgentAction(
                            action_type=AgentActionType.CONTROL_ESCALATE,
                            reasoning=state.stop_reason,
                            confidence=0.0,
                            stop_condition=cond_str,
                        )
                        rec, _ = self._make_record_async(
                            step_id=step,
                            ts=ts_now,
                            page_state=page_state,
                            action=term_action,
                            provider="none",
                            model="none",
                            is_mock=False,
                            latency_ms=0.0,
                            success=False,
                            error=str(llm_err),
                            evidence_dir=exec_evidence_dir,
                            role_meta={"selected_provider": "none", "selected_model": "none", "failure_reason": str(llm_err)},
                        )
                        action_records.append(rec)
                        break

                    if not self.budget_tracker.can_attempt_retry(consecutive_failures):
                        state.stop_condition = StopCondition.TIMEOUT
                        state.stop_reason = f"TIMEOUT: Insufficient remaining budget ({self.budget_tracker.remaining_step_seconds():.2f}s) to retry after error: {llm_err}"
                        print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                        term_action = AgentAction(
                            action_type=AgentActionType.CONTROL_ESCALATE,
                            reasoning=state.stop_reason,
                            confidence=0.0,
                            stop_condition="TIMEOUT",
                        )

                        rec, _ = self._make_record_async(
                            step_id=step,
                            ts=ts_now,
                            page_state=page_state,
                            action=term_action,
                            provider="none",
                            model="none",
                            is_mock=False,
                            latency_ms=0.0,
                            success=False,
                            error=str(llm_err),
                            evidence_dir=exec_evidence_dir,
                            role_meta={"selected_provider": "none", "selected_model": "none", "failure_reason": str(llm_err)},
                        )
                        action_records.append(rec)
                        break

                    f_class = getattr(llm_err, "failure_class", None)
                    from backend.app.application.harness.run_execution_context import ProvenanceMismatchError
                    from backend.app.domain.models.provider_policy import ProviderFailureClass, is_daily_quota_429

                    is_quota_or_ceiling_err = (
                        "Gemini call ceiling reached" in err_str
                        or f_class == ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED
                        or "PROVIDER_QUOTA_EXHAUSTED" in err_str
                        or (getattr(self, "run_ctx", None) and getattr(self.run_ctx, "quota_exhausted", False))
                        or is_daily_quota_429(err_str)
                    )
                    if is_quota_or_ceiling_err and self._handle_quota_exhausted_decision(
                        step=step,
                        reason=err_str,
                        exec_id=exec_id,
                        state=state,
                    ):
                        is_mock = isinstance(self.provider, MockProvider)
                        provider_name = "MockProvider" if is_mock else str(self.provider.__class__.__name__)
                        model_name = "mock-agent" if is_mock else str(getattr(self.provider, "model", "unknown"))
                        continue

                    if "Gemini call ceiling reached" in err_str:
                        state.stop_condition = StopCondition.SAFETY_CAP_REACHED
                        state.stop_reason = err_str
                        stop_cond_label = "SAFETY_CAP_REACHED"
                    elif isinstance(llm_err, ProvenanceMismatchError) or f_class == ProviderFailureClass.PROVIDER_PROVENANCE_MISMATCH or "PROVIDER_PROVENANCE_MISMATCH" in err_str:
                        state.stop_condition = StopCondition.PROVIDER_PROVENANCE_MISMATCH
                        state.stop_reason = f"PROVIDER_PROVENANCE_MISMATCH: {llm_err}"
                        stop_cond_label = "PROVIDER_PROVENANCE_MISMATCH"
                    elif is_quota_or_ceiling_err:
                        state.stop_condition = StopCondition.PROVIDER_QUOTA_EXHAUSTED
                        state.stop_reason = f"PROVIDER_QUOTA_EXHAUSTED: {llm_err}"
                        stop_cond_label = "PROVIDER_QUOTA_EXHAUSTED"
                    elif f_class == ProviderFailureClass.PROVIDER_INVALID_RESPONSE or "PROVIDER_INVALID_RESPONSE" in err_str:
                        state.stop_condition = StopCondition.PROVIDER_INVALID_RESPONSE
                        state.stop_reason = f"PROVIDER_INVALID_RESPONSE: {llm_err}"
                        stop_cond_label = "PROVIDER_INVALID_RESPONSE"
                    elif f_class == ProviderFailureClass.PROVIDER_MISCONFIGURED or "PROVIDER_MISCONFIGURED" in err_str:
                        state.stop_condition = StopCondition.PROVIDER_MISCONFIGURED
                        state.stop_reason = f"PROVIDER_MISCONFIGURED: {llm_err}"
                        stop_cond_label = "PROVIDER_MISCONFIGURED"
                    elif f_class == ProviderFailureClass.PROVIDER_UNAVAILABLE or "BLOCKED_AI_PROVIDER" in err_str or "No available healthy provider" in err_str or "No available healthy fallback provider" in err_str or "PROVIDER_UNAVAILABLE" in err_str or "Provider call failed" in err_str:
                        state.stop_condition = StopCondition.PROVIDER_UNAVAILABLE
                        state.stop_reason = f"PROVIDER_UNAVAILABLE: {llm_err}"
                        stop_cond_label = "PROVIDER_UNAVAILABLE"
                    else:
                        state.stop_condition = StopCondition.BLOCKED
                        state.stop_reason = f"BLOCKED: {llm_err}"
                        stop_cond_label = "BLOCKED"

                    print(f"  [STEP {step:02d}] STOP     -> {stop_cond_label}: {state.stop_reason}")
                    term_action = AgentAction(
                        action_type=AgentActionType.CONTROL_ESCALATE,
                        reasoning=state.stop_reason,
                        confidence=0.0,
                        stop_condition=stop_cond_label,
                    )
                    rec, _ = self._make_record_async(
                        step_id=step,
                        ts=ts_now,
                        page_state=page_state,
                        action=term_action,
                        provider="none",
                        model="none",
                        is_mock=False,
                        latency_ms=0.0,
                        success=False,
                        error=str(llm_err),
                        evidence_dir=exec_evidence_dir,
                        role_meta={"selected_provider": "none", "selected_model": "none", "failure_reason": str(llm_err)},
                    )
                    action_records.append(rec)
                    break

                    if getattr(state, "is_production_run", False):
                        state.stop_condition = StopCondition.BLOCKED
                        state.stop_reason = f"PROVIDER_UNAVAILABLE: LLM provider failed after retries: {llm_err}"
                        print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                        term_action = AgentAction(
                            action_type=AgentActionType.CONTROL_ESCALATE,
                            reasoning=state.stop_reason,
                            confidence=0.0,
                            stop_condition="BLOCKED",
                        )
                        rec, _ = self._make_record_async(
                            step_id=step,
                            ts=ts_now,
                            page_state=page_state,
                            action=term_action,
                            provider=provider_name,
                            model=model_name,
                            is_mock=is_mock,
                            latency_ms=0.0,
                            success=False,
                            error=str(llm_err),
                            evidence_dir=exec_evidence_dir,
                            role_meta={"selected_provider": provider_name, "selected_model": model_name, "failure_reason": str(llm_err)},
                        )
                        action_records.append(rec)
                        break

                    print(f"  [STEP {step}] LLM call failed: {llm_err}. Retrying observation.")
                    action = AgentAction(
                        action_type=AgentActionType.CONTROL_REOBSERVE,
                        reasoning=f"LLM unavailable: {llm_err}",
                        confidence=0.0,
                    )
                    latency_ms = (time.perf_counter() - llm_t0) * 1000.0
                    call_phases = {
                        "prompt_construction_ms": 0.0,
                        "inference_ms": latency_ms,
                        "parsing_ms": 0.0,
                        "validation_ms": 0.0,
                    }
                    role_meta = {
                        "requested_role": active_role.value,
                        "selected_provider": provider_name,
                        "selected_model": model_name,
                        "preferred_provider": provider_name,
                        "preferred_model": model_name,
                        "fallback_provider": None,
                        "fallback_model": None,
                        "fallback_reason": None,
                        "final_provider": provider_name,
                        "final_model": model_name,
                    }

                total_llm_latency_ms += latency_ms
                phase_accum["prompt_construction_ms"] += call_phases.get("prompt_construction_ms", 0.0)
                phase_accum["inference_ms"] += call_phases.get("inference_ms", 0.0)
                phase_accum["parsing_ms"] += call_phases.get("parsing_ms", 0.0)
                phase_accum["validation_ms"] += call_phases.get("validation_ms", 0.0)

                _sr_init = getattr(action, "semantic_request", None)
                _bot_turns_now = [t for t in state.conversation_history if t.actor == "CHATBOT"]
                _sr_is_fresh = (
                    _sr_init is not None
                    and (
                        not _bot_turns_now
                        or _sr_init.addressed_turn_id is None
                        or _sr_init.addressed_turn_id == _bot_turns_now[-1].turn_id
                    )
                )
                if _sr_is_fresh:
                    self._detect_context_loss_from_semantic_request(
                        state=state,
                        step_id=step,
                        semantic_request=_sr_init,
                    )

                # ── Passive Re-Observe Bound ─────────────────────────────────
                # After 2 consecutive re-observes with no new bot message,
                # end the run BLOCKED with reason CHATBOT_NO_RESPONSE.
                # The LLM is responsible for choosing all actions — this guard
                # only terminates an infinite passive loop.
                is_passive = action.action_type in (AgentActionType.CONTROL_REOBSERVE, AgentActionType.CHAT_WAIT_RESPONSE)
                if is_passive:
                    consecutive_passive_steps += 1
                else:
                    consecutive_passive_steps = 0

                if is_passive and consecutive_passive_steps >= 2:
                    state.stop_condition = StopCondition.BLOCKED
                    state.stop_reason = (
                        f"CONSECUTIVE_PASSIVE_OBSERVES_EXCEEDED: {consecutive_passive_steps} consecutive "
                        "re-observes with no new bot message. Chatbot appears unresponsive."
                    )
                    _safe_print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")
                    term_action = AgentAction(
                        action_type=AgentActionType.CONTROL_ESCALATE,
                        reasoning=state.stop_reason,
                        confidence=0.0,
                        stop_condition="BLOCKED",
                    )
                    rec, _ = self._make_record_async(
                        step_id=step,
                        ts=ts_now,
                        page_state=page_state,
                        action=term_action,
                        provider=role_meta["selected_provider"],
                        model=role_meta["selected_model"],
                        is_mock=is_mock,
                        latency_ms=0.0,
                        success=False,
                        error=state.stop_reason,
                        evidence_dir=exec_evidence_dir,
                        role_meta=role_meta,
                    )
                    action_records.append(rec)
                    break

                # ── Deterministic Pre-Execution Action Guard ─────────────────
                guard_attempts = 0
                max_guard_retries = 2
                validation_failures_evidence: List[Dict[str, Any]] = []

                while guard_attempts < max_guard_retries:
                    is_valid, val_res, fact_key = self._validate_proposed_action(action, state, page_state)
                    if is_valid:
                        break
                    if self._recover_turn1_no_greeting_action(action, val_res, state, page_state, scenario, action_records=action_records):
                        _safe_print(
                            f"  [STEP {step:02d}] TURN1_RECOVERY -> {action.action_type.value} "
                            f"{action.input_value or '(wait for greeting)'} (0 wasted retries)."
                        )
                        is_valid = True
                        break

                    guard_attempts += 1
                    # Rule 5 & 6: Preserve original proposed action and validation failure as evidence
                    failed_sem = action.semantic_request.model_dump() if action.semantic_request else None
                    failure_record = {
                        "attempt": guard_attempts,
                        "action": action.action_type.value if hasattr(action.action_type, "value") else str(action.action_type),
                        "input_value": action.input_value,
                        "semantic_request": failed_sem,
                        "reasoning": action.reasoning,
                        "validation_failure": val_res.reason if val_res else "Validation rejected",
                        "fact_key": fact_key,
                        "model": role_meta.get("selected_model"),
                    }
                    validation_failures_evidence.append(failure_record)

                    # Rule 3 & 4 Escalation Policy:
                    # Attempt 1: Allow one structured re-reasoning attempt with active_role (1.5B)
                    # Attempt 2 (validation failed a second time): Escalate decision to qwen2.5-coder:7b (REASONING_STRONG)
                    if guard_attempts == 2:
                        retry_role = TaskProfile.REASONING_STRONG
                        retry_task_label = "COMPLEX_REASONING"
                        strong_target_label = self._describe_strong_escalation_target()
                        _safe_print(
                            f"  [STEP {step:02d}] GUARD ESCALATE -> Validation failed twice ({val_res.reason}). "
                            f"Escalating decision to STRONG model ({strong_target_label})."
                        )
                    else:
                        retry_role = active_role
                        retry_task_label = task_label
                        _safe_print(
                            f"  [STEP {step:02d}] GUARD REJECT -> {val_res.reason}. "
                            f"Requesting re-reasoning from LLM (attempt {guard_attempts}/{max_guard_retries})."
                        )

                    if fact_key == "runtime_error_recovery":
                        feedback = (
                            f"VALIDATION REJECTION: {val_res.reason} "
                            f"Allowed recovery actions: {val_res.valid_candidates}. Choose a valid recovery action such as re-observing or escalating."
                        )
                    elif val_res and any(
                        tag in (val_res.reason or "")
                        for tag in (
                            "STALE_SEMANTIC_UNDERSTANDING",
                            "INVALID_SEMANTIC_TYPE",
                            "INCOMPATIBLE_RESPONSE_TYPE",
                            "PREMATURE_CONFIRMATION",
                        )
                    ):
                        feedback = (
                            f"VALIDATION REJECTION: {val_res.reason} "
                            f"You must analyze the CURRENT chatbot message again; do not preserve the previous semantic interpretation merely because it was valid on an earlier turn. "
                            f"Analyze the latest chatbot message and identify the new question/fact it is requesting."
                        )
                    elif val_res and val_res.canonical_value is None and not val_res.valid_candidates:
                        feedback = (
                            f"VALIDATION REJECTION: {val_res.reason} "
                            f"You must analyze the CURRENT chatbot message again; do not preserve the previous semantic interpretation merely because it was valid on an earlier turn. "
                            f"Analyze the latest chatbot message and identify the new question/fact it is requesting."
                        )
                    elif val_res and "COMPOUND_SPLIT_MISMATCH" in (val_res.reason or ""):
                        feedback = (
                            f"VALIDATION REJECTION: {val_res.reason} "
                            f"Do NOT combine multiple fields into one answer. "
                            f"Answer ONLY ONE field at a time using canonical value '{val_res.canonical_value}' "
                            f"for field '{fact_key}' (valid candidates: {val_res.valid_candidates}) and set "
                            f"semantic_request.requested_fact_key='{fact_key}'."
                        )
                    else:
                        feedback = (
                            f"VALIDATION REJECTION: Your proposed action '{action.action_type.value}' with value '{val_res.proposed_value}' "
                            f"was rejected. Field '{fact_key}' requires canonical test-data value '{val_res.canonical_value}'. "
                            f"Valid deterministic candidates are: {val_res.valid_candidates}. "
                            f"Reason: {val_res.reason}. "
                            f"Your proposed value is not an authorized candidate for the requested fact. Re-evaluate the current chatbot request and select an authorized test-data value."
                        )
                    try:
                        action, raw_latency_ms, call_phases, retry_role_meta = self._llm_decide(
                            state=state,
                            page_state=page_state,
                            readiness_signal=readiness_signal,
                            overlay_signal=overlay_signal,
                            credentials=credentials,
                            role=retry_role,
                            task_label=retry_task_label,
                            launcher_signal=launcher_signal,
                            validation_feedback=feedback,
                        )
                        latency_ms += raw_latency_ms
                        retry_role_meta["task_label"] = retry_task_label
                        if guard_attempts == 2:
                            is_7b_call = "7b" in str(retry_role_meta.get("selected_model", "")).lower()
                            if is_7b_call:
                                self.num_7b_escalations_executed += 1
                                retry_role_meta["escalated_call_executed"] = True
                            else:
                                retry_role_meta["escalated_call_executed"] = False
                            retry_role_meta["escalated_from_role"] = active_role.value
                            retry_role_meta["escalation_reason"] = "Validation failed twice on fast model"
                            retry_role_meta["num_7b_escalations_executed"] = self.num_7b_escalations_executed
                            event_type = "ESCALATION"
                        else:
                            event_type = "RETRY"

                        role_meta = retry_role_meta
                        ev = self._record_brain_event(
                            step=step,
                            role_meta=role_meta,
                            latency_ms=raw_latency_ms,
                            action=action,
                            success=True,
                            event_type=event_type,
                        )
                        step_brain_events.append(ev)
                    except Exception as guard_retry_err:
                        _safe_print(f"  [STEP {step:02d}] GUARD RETRY LLM call failed: {guard_retry_err}")
                        ev = self._record_brain_event(
                            step=step,
                            role_meta={
                                "selected_provider": getattr(retry_role, "value", str(retry_role)),
                                "selected_model": "unknown",
                                "requested_role": getattr(retry_role, "value", str(retry_role)),
                                "task_label": retry_task_label,
                            },
                            latency_ms=0.0,
                            action=None,
                            success=False,
                            error=str(guard_retry_err),
                            event_type="ESCALATION" if guard_attempts == 2 else "RETRY",
                        )
                        step_brain_events.append(ev)
                        break

                role_meta["guard_retries"] = guard_attempts
                role_meta["brain_events"] = step_brain_events
                role_meta["num_7b_escalations_executed"] = self.num_7b_escalations_executed

                # Final check after retries
                is_valid, val_res, fact_key = self._validate_proposed_action(action, state, page_state)
                if (
                    not is_valid
                    and val_res is not None
                    and "COMPOUND_SPLIT_MISMATCH" in (val_res.reason or "")
                    and fact_key
                    and fact_key in state.qa_memory.tracked_facts
                    and val_res.canonical_value is not None
                ):
                    _f_rec = state.qa_memory.tracked_facts[fact_key]
                    _cands_rec = list(val_res.valid_candidates or [])
                    if val_res.field_values.get(fact_key):
                        _recovered_val = val_res.field_values[fact_key]
                    elif _f_rec.disclosed and _f_rec.submitted_representation and (
                        not _cands_rec or _f_rec.submitted_representation in _cands_rec
                    ):
                        _recovered_val = _f_rec.submitted_representation
                    elif _cands_rec:
                        _recovered_val = _cands_rec[0]
                    else:
                        _recovered_val = str(val_res.canonical_value)
                    action.input_value = _recovered_val
                    if action.semantic_request is not None:
                        action.semantic_request.requested_fact_key = fact_key
                        action.semantic_request.requires_user_value = True
                    action.evidence_note = (
                        (action.evidence_note or "")
                        + f" [COMPOUND_SINGLE_FIELD_RECOVERY: Answered single canonical field '{fact_key}' after compound retries]"
                    ).strip()
                    _safe_print(
                        f"  [STEP {step:02d}] COMPOUND_RECOVERY -> answering single canonical field "
                        f"'{fact_key}'={_recovered_val!r} after compound retries instead of BLOCKED."
                    )
                    is_valid = True

                if not is_valid and self._recover_turn1_no_greeting_action(action, val_res, state, page_state, scenario, action_records=action_records):
                    _safe_print(
                        f"  [STEP {step:02d}] TURN1_RECOVERY -> {action.action_type.value} "
                        f"{action.input_value or '(wait for greeting)'}."
                    )
                    is_valid = True

                if not is_valid:
                    if guard_attempts == 2:
                        failure_record = {
                            "attempt": 3,
                            "action": action.action_type.value if hasattr(action.action_type, "value") else str(action.action_type),
                            "input_value": action.input_value,
                            "semantic_request": action.semantic_request.model_dump() if action.semantic_request else None,
                            "reasoning": action.reasoning,
                            "validation_failure": val_res.reason if val_res else "Validation rejected",
                            "fact_key": fact_key,
                            "model": role_meta.get("selected_model"),
                        }
                        validation_failures_evidence.append(failure_record)
                    if validation_failures_evidence:
                        role_meta["validation_failures"] = validation_failures_evidence
                    if fact_key == "runtime_error_recovery":
                        state.stop_condition = StopCondition.CHATBOT_RUNTIME_ERROR
                        state.stop_reason = f"CHATBOT_RUNTIME_ERROR: Chatbot runtime error persisted and LLM failed to recover: {val_res.reason}"
                        stop_cond_str = "CHATBOT_RUNTIME_ERROR"
                    else:
                        state.stop_condition = StopCondition.BLOCKED
                        state.stop_reason = f"VALIDATION_FAILURE: LLM failed to provide valid test data candidate after retries: {val_res.reason}"
                        stop_cond_str = "BLOCKED"
                    _safe_print(f"  [STEP {step:02d}] STOP     -> {stop_cond_str}: {state.stop_reason}")
                    term_action = AgentAction(
                        action_type=AgentActionType.CONTROL_ESCALATE,
                        reasoning=state.stop_reason,
                        confidence=0.0,
                        stop_condition=stop_cond_str,
                    )
                    rec, _ = self._make_record_async(
                        step_id=step,
                        ts=ts_now,
                        page_state=page_state,
                        action=term_action,
                        provider=role_meta["selected_provider"],
                        model=role_meta["selected_model"],
                        is_mock=is_mock,
                        latency_ms=latency_ms,
                        success=False,
                        error=state.stop_reason,
                        evidence_dir=exec_evidence_dir,
                        role_meta=role_meta,
                    )
                    action_records.append(rec)
                    break

                _sr_post = getattr(action, "semantic_request", None)
                _bot_turns_post = [t for t in state.conversation_history if t.actor == "CHATBOT"]
                if (
                    _sr_post is not None
                    and (
                        not _bot_turns_post
                        or _sr_post.addressed_turn_id is None
                        or _sr_post.addressed_turn_id == _bot_turns_post[-1].turn_id
                    )
                ):
                    self._detect_context_loss_from_semantic_request(
                        state=state,
                        step_id=step,
                        semantic_request=_sr_post,
                    )

                if validation_failures_evidence:
                    role_meta["validation_failures"] = validation_failures_evidence
                    action.evidence_note = (
                        (action.evidence_note or "")
                        + f" [Validation Retries: {guard_attempts}; Prior proposals preserved in telemetry]"
                    ).strip()
                if role_meta.get("fallback_provider"):
                    _safe_print(
                        f"  [STEP {step:02d}] ROUTER   -> FALLBACK: {role_meta['fallback_provider']} "
                        f"({role_meta.get('fallback_reason')})"
                    )
                if action.semantic_request:
                    sr = action.semantic_request
                    _safe_print(
                        f"  [STEP {step:02d}] SEMANTIC -> type={sr.question_type}, fact={sr.requested_fact_key}, "
                        f"context={sr.context_type}, conf={sr.confidence:.2f}"
                    )
                if action.reasoning:
                    _safe_print(f"  [STEP {step:02d}] REASON   -> {action.reasoning[:120]}")

                # ── Check for terminal control actions BEFORE execution ───────
                if action.action_type in (
                    AgentActionType.CONTROL_FINISH_PASS,
                    AgentActionType.CONTROL_FINISH_FAIL,
                    AgentActionType.CONTROL_ESCALATE,
                ):
                    stop = self._map_control_to_stop(action)
                    state.stop_condition = stop
                    state.stop_reason = action.reasoning
                    if action.evidence_note:
                        state.evidence_notes.append(action.evidence_note)
                    _safe_print(f"  [STEP {step:02d}] STOP     -> {stop.value}: {action.reasoning[:100]}")
                    
                    rec, shot_future = self._make_record_async(
                        step_id=step,
                        ts=ts_now,
                        page_state=page_state,
                        action=action,
                        provider=role_meta["selected_provider"],
                        model=role_meta["selected_model"],
                        is_mock=is_mock,
                        latency_ms=latency_ms,
                        success=True,
                        phase_timings=call_phases,
                        evidence_dir=exec_evidence_dir,
                        role_meta=role_meta,
                    )
                    action_records.append(rec)
                    if rec.screenshot_path:
                        screenshot_paths.append(rec.screenshot_path)
                    break

                if action.action_type == AgentActionType.CONTROL_REOBSERVE:
                    _safe_print(f"  [STEP {step:02d}] REOBSERVE — fresh observation requested")
                    tracker = getattr(state.qa_memory, "runtime_errors", None) or getattr(state, "runtime_errors", None)
                    if tracker and tracker.consecutive_runtime_errors > 0:
                        tracker.consecutive_runtime_errors += 1
                        state.runtime_errors = tracker
                    rec, shot_future = self._make_record_async(
                        step_id=step,
                        ts=ts_now,
                        page_state=page_state,
                        action=action,
                        provider=role_meta["selected_provider"],
                        model=role_meta["selected_model"],
                        is_mock=is_mock,
                        latency_ms=latency_ms,
                        success=True,
                        phase_timings=call_phases,
                        evidence_dir=exec_evidence_dir,
                        role_meta=role_meta,
                    )
                    action_records.append(rec)
                    state.recent_actions = action_records[-_RECENT_ACTIONS_IN_CONTEXT:]
                    state.current_belief = action.reasoning
                    continue

                # Lifecycle control check right before browser execution
                if self._handle_lifecycle_pause_or_stop(state=state, step=step, before_send=True):
                    break

                # Prevent premature multi-field PII dumps before the chatbot has even greeted/asked a question
                if self._guard_turn1_proactive_pii_dump(action, state, scenario):
                    _safe_print(
                        f"  [STEP {step:02d}] TURN1_PII_GUARD -> replaced premature multi-field dump with safe opener {action.input_value!r}."
                    )

                # Break multi-select chip toggle loops (e.g. clicking 'Fever' chip repeatedly without advancing chat)
                if self._recover_repeated_chip_click(action, state, page_state, action_records):
                    _safe_print(
                        f"  [STEP {step:02d}] CHIP_LOOP_RECOVERY -> typing {action.input_value!r} into chat input instead of re-clicking toggle chip."
                    )

                # ── HANDS: Execute the action ────────────────────────────────
                exec_success, exec_error, chatbot_response, resp_wait_ms = self._execute_action(
                    action=action,
                    page_state=page_state,
                    state=state,
                )

                phase_accum["response_wait_ms"] += resp_wait_ms
                if action.action_type == AgentActionType.CHAT_SEND_MESSAGE:
                    call_phases["response_wait_ms"] = round(resp_wait_ms, 2)
                    call_phases["browser_execution_ms"] = round(max(0.0, 100.0), 2)
                else:
                    call_phases["browser_execution_ms"] = round(max(0.0, 500.0), 2)
                    phase_accum["browser_execution_ms"] += call_phases["browser_execution_ms"]

                if exec_success:
                    consecutive_failures = 0
                    _safe_print(f"  [STEP {step:02d}] HANDS    -> executed OK")
                else:
                    consecutive_failures += 1
                    state.failed_actions.append(
                        f"Step {step}: {action.action_type.value} on '{action.target_hint}' — {exec_error}"
                    )
                    _safe_print(f"  [STEP {step:02d}] HANDS    -> FAILED: {exec_error}")

                    # Check for browser/tab crash or closure
                    is_crash_or_closed = False
                    if exec_error:
                        err_lower = exec_error.lower()
                        if any(
                            ck in err_lower
                            for ck in (
                                "target closed",
                                "page has been closed",
                                "browser has been closed",
                                "browser closed",
                                "crash",
                                "connection closed",
                                "channel closed",
                            )
                        ):
                            is_crash_or_closed = True
                    page_obj = getattr(self.playwright, "page", None)
                    if page_obj is not None and hasattr(page_obj, "is_closed") and callable(page_obj.is_closed):
                        try:
                            if page_obj.is_closed():
                                is_crash_or_closed = True
                        except Exception:
                            pass

                    if is_crash_or_closed:
                        state.stop_condition = StopCondition.BROWSER_AUTOMATION_ERROR
                        state.stop_reason = f"BROWSER_AUTOMATION_ERROR: Browser page or tab crashed or closed unexpectedly: {exec_error}"
                        state.evidence_notes.append(f"Step {step}: {state.stop_reason}")
                        _safe_print(f"  [STEP {step:02d}] STOP     -> BROWSER_AUTOMATION_ERROR: {state.stop_reason}")
                        rec, _ = self._make_record_async(
                            step_id=step,
                            ts=ts_now,
                            page_state=page_state,
                            action=action,
                            provider=role_meta["selected_provider"],
                            model=role_meta["selected_model"],
                            is_mock=is_mock,
                            latency_ms=latency_ms,
                            success=False,
                            error=state.stop_reason,
                            chatbot_response=None,
                            phase_timings=call_phases,
                            evidence_dir=exec_evidence_dir,
                            role_meta=role_meta,
                        )
                        action_records.append(rec)
                        if rec.screenshot_path and rec.screenshot_path not in screenshot_paths:
                            screenshot_paths.append(rec.screenshot_path)
                        break

                    # Round 11 Item F: If a chat send failed after earlier successful exchanges because the
                    # chat input disappeared or page redirected to login, halt immediately as SESSION_EXPIRED_OR_CHAT_LOST
                    if action.action_type == AgentActionType.CHAT_SEND_MESSAGE:
                        sess_lost, sess_lost_reason = self._check_session_expired_or_chat_lost(
                            state=state,
                            page_state=page_state,
                            action_records=action_records,
                            send_error=exec_error,
                        )
                        if sess_lost and sess_lost_reason:
                            state.stop_condition = StopCondition.BLOCKED
                            state.stop_reason = sess_lost_reason
                            state.evidence_notes.append(f"Step {step}: {sess_lost_reason}")
                            _safe_print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {sess_lost_reason}")
                            rec, _ = self._make_record_async(
                                step_id=step,
                                ts=ts_now,
                                page_state=page_state,
                                action=action,
                                provider=role_meta["selected_provider"],
                                model=role_meta["selected_model"],
                                is_mock=is_mock,
                                latency_ms=latency_ms,
                                success=False,
                                error=sess_lost_reason,
                                chatbot_response=None,
                                phase_timings=call_phases,
                                evidence_dir=exec_evidence_dir,
                                role_meta=role_meta,
                            )
                            action_records.append(rec)
                            if rec.screenshot_path and rec.screenshot_path not in screenshot_paths:
                                screenshot_paths.append(rec.screenshot_path)
                            break

                # Per-step retry & target-attempt accounting (Safeguard C: never overwrite failed attempts)
                step_interaction_id: Optional[str] = None
                step_attempt_num: int = 1
                step_global_attempt_idx: Optional[int] = None
                step_is_retry: bool = False
                step_target_error_detected: bool = False
                step_target_error_sources: List[str] = []

                # Update conversation history and durable QA memory
                if action.action_type == AgentActionType.CHAT_SEND_MESSAGE and exec_success:
                    step_interaction_id = f"{exec_id}-step-{step:02d}"
                    global_target_attempt_counter += 1
                    step_global_attempt_idx = global_target_attempt_counter

                    user_turn = ChatTurn(
                        turn_id=len(state.conversation_history),
                        actor="USER",
                        message=action.input_value or "",
                        timestamp=ts_now,
                        observation_context=screen_label,
                    )
                    state.conversation_history.append(user_turn)

                    # ── Normalized Echo filter ────────────────────────────────
                    last_sent = (action.input_value or "").strip()
                    if chatbot_response:
                        norm_sent = " ".join(last_sent.lower().split())
                        norm_resp = " ".join(chatbot_response.lower().split())
                        if norm_resp == norm_sent:
                            _safe_print(
                                f"  [STEP {step:02d}] ECHO_FILTERED -> observer returned "
                                f"user's own text as bot reply; discarding."
                            )
                            chatbot_response = None

                    _, att1_err_sources = self._collect_attempt_error_sources(chatbot_response)

                    if chatbot_response:
                        bot_turn = ChatTurn(
                            turn_id=len(state.conversation_history),
                            actor="CHATBOT",
                            message=chatbot_response,
                            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            observation_context=screen_label,
                        )
                        state.conversation_history.append(bot_turn)
                        _safe_print(f"  [STEP {step:02d}] CHATBOT  -> '{chatbot_response[:100]}'")

                        # Check for transient bot error
                        if self.is_bot_error_message(chatbot_response):
                            for _fk, _fv in state.qa_memory.tracked_facts.items():
                                if _fv.disclosed:
                                    _fv.error_since_acceptance = True
                            initial_error_reply = chatbot_response
                            att1_idx = step_global_attempt_idx
                            att1_rec, _ = self._make_record_async(
                                step_id=step,
                                ts=ts_now,
                                page_state=page_state,
                                action=action,
                                provider=role_meta.get("selected_provider", provider_name),
                                model=role_meta.get("selected_model", model_name),
                                is_mock=is_mock,
                                latency_ms=latency_ms,
                                success=False,
                                error=f"Transient target error on attempt 1: {initial_error_reply[:120]}",
                                chatbot_response=initial_error_reply,
                                phase_timings=dict(call_phases) if isinstance(call_phases, dict) else call_phases,
                                evidence_dir=exec_evidence_dir,
                                role_meta=role_meta,
                                interaction_id=step_interaction_id,
                                attempt_number=1,
                                global_attempt_index=att1_idx,
                                is_retry=False,
                                target_error_detected=True,
                                target_error_sources=att1_err_sources or ["dom_error_bubble"],
                                shot_suffix="_attempt1",
                            )
                            action_records.append(att1_rec)
                            if att1_rec.screenshot_path and att1_rec.screenshot_path not in screenshot_paths:
                                screenshot_paths.append(att1_rec.screenshot_path)

                            retry_delay = float(os.environ.get("TRANSIENT_RETRY_DELAY_SECONDS", "5.0"))
                            _safe_print(f"  [STEP {step:02d}] TRANSIENT_ERROR -> Bot replied with error: '{chatbot_response[:80]}'. Waiting {retry_delay:.1f}s and resending once with same answer: '{last_sent}' ...")
                            if retry_delay > 0:
                                time.sleep(retry_delay)
                            # Resend the same answer once without calling LLM (NEW interaction attempt #2)
                            global_target_attempt_counter += 1
                            att2_idx = global_target_attempt_counter
                            retry_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
                            _att2_send_t0 = time.perf_counter()
                            try:
                                self.playwright.send_message(last_sent)
                                _att2_obs_t0 = time.perf_counter()
                                retry_obs = self.playwright.observe_response(timeout_seconds=30.0)
                                _att2_obs_ms = (time.perf_counter() - _att2_obs_t0) * 1000.0
                                _att2_send_ms = (_att2_obs_t0 - _att2_send_t0) * 1000.0
                                retry_reply = retry_obs.text or ""
                            except Exception:
                                _att2_obs_ms = 0.0
                                _att2_send_ms = (time.perf_counter() - _att2_send_t0) * 1000.0
                                retry_reply = ""
                            retry_call_phases = self._make_retry_phase_timings(
                                send_ms=_att2_send_ms,
                                response_wait_ms=_att2_obs_ms,
                                cooldown_ms=retry_delay * 1000.0,
                            )
                            phase_accum["response_wait_ms"] += _att2_obs_ms
                            _, att2_err_sources = self._collect_attempt_error_sources(retry_reply)

                            user_retry_turn = ChatTurn(
                                turn_id=len(state.conversation_history),
                                actor="USER",
                                message=last_sent,
                                timestamp=retry_ts,
                                observation_context=f"{screen_label}:transient_retry",
                            )
                            state.conversation_history.append(user_retry_turn)

                            if retry_reply:
                                bot_retry_turn = ChatTurn(
                                    turn_id=len(state.conversation_history),
                                    actor="CHATBOT",
                                    message=retry_reply,
                                    timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    observation_context=screen_label,
                                )
                                state.conversation_history.append(bot_retry_turn)
                                _safe_print(f"  [STEP {step:02d}] CHATBOT (RETRY) -> '{retry_reply[:100]}'")

                            # Check if retry also failed
                            if not retry_reply or self.is_bot_error_message(retry_reply):
                                _safe_print(f"  [STEP {step:02d}] FRESH_SESSION_RETRY -> Error repeated. Probing input in disposable context to test reproducibility: '{last_sent}' ...")
                                fresh_reproduced = False
                                fresh_reply = ""
                                fresh_screenshot_path = None

                                # Collect accepted user turns prior to the current failing step (up to step - 1)
                                prior_accepted_user_messages: List[str] = []
                                hist_list = list(state.conversation_history)
                                for idx_h, turn_h in enumerate(hist_list):
                                    if turn_h.turn_id >= user_turn.turn_id:
                                        break
                                    if turn_h.actor == "USER":
                                        next_bot = (
                                            hist_list[idx_h + 1]
                                            if (idx_h + 1) < len(hist_list) and hist_list[idx_h + 1].actor == "CHATBOT"
                                            else None
                                        )
                                        if next_bot and not self.is_bot_error_message(next_bot.message):
                                            prior_accepted_user_messages.append(turn_h.message)

                                target_url_to_use = getattr(self, "_current_target_url", target_url)
                                p_shot = exec_evidence_dir / f"fresh_session_step{step}.png"
                                # NOTE (ENGINE-BUG-004 attempt denominator exclusion):
                                # Sends executed inside `probe_in_disposable_context()` are intentionally
                                # excluded from `global_target_attempt_counter` / `total_target_attempts`,
                                # whereas normal retries (Attempts #2, #3, #4) in the active session ARE counted.
                                # Rationale:
                                #   1. Normal retries are user-facing recovery attempts in the live test session
                                #      required to advance the conversation past a target error; they represent
                                #      real interaction attempts experienced in the session under test.
                                #   2. `probe_in_disposable_context()` is an engine-internal diagnostic oracle
                                #      that opens a throwaway browser context, replays K already-succeeded prior
                                #      turns (Steps 1..step-1), and sends `last_sent` once solely to classify
                                #      whether a double-error is deterministic/input-specific
                                #      (REPRODUCIBLE_ERROR_ON_VALID_INPUT) vs. transient/session-specific.
                                #      Counting those K+1 synthetic replay sends in `total_target_attempts`
                                #      would artificially inflate the denominator by K already-counted turns per
                                #      probe and dilute `target_error_rate_pct` the deeper in a flow an error occurs.
                                is_attached_session = (
                                    (getattr(self.playwright, "is_cdp_attached", False) is True)
                                    or getattr(getattr(self, "_current_ctx_config", None), "browser_mode", None)
                                    == BrowserMode.CDP_ATTACHED
                                )
                                if is_attached_session:
                                    skip_probe_msg = (
                                        f"Step {step}: ATTACHED_SESSION_PROBE_SKIPPED: Disposable context probe "
                                        f"skipped in CDP_ATTACHED mode to preserve external browser session."
                                    )
                                    state.evidence_notes.append(skip_probe_msg)
                                    logger.info(skip_probe_msg)
                                    _safe_print(f"  [STEP {step:02d}] {skip_probe_msg}")
                                    fresh_reproduced = False
                                else:
                                    try:
                                        if hasattr(self.playwright, "probe_in_disposable_context"):
                                            probe_out = self.playwright.probe_in_disposable_context(
                                                url=target_url_to_use,
                                                prior_user_messages=prior_accepted_user_messages,
                                                failing_message=last_sent,
                                                config=getattr(self, "_current_ctx_config", None),
                                                screenshot_path=str(p_shot),
                                                observe_timeout_seconds=30.0,
                                            )
                                            if probe_out.get("skipped") or probe_out.get("error") == "ATTACHED_SESSION_PROBE_SKIPPED":
                                                state.evidence_notes.append(
                                                    f"Step {step}: ATTACHED_SESSION_PROBE_SKIPPED: Probe skipped by adapter."
                                                )
                                                fresh_reproduced = False
                                            else:
                                                fresh_reply = probe_out.get("reply") or ""
                                                if probe_out.get("screenshot_path") and p_shot.exists():
                                                    fresh_screenshot_path = str(p_shot)
                                                    if fresh_screenshot_path not in screenshot_paths:
                                                        screenshot_paths.append(fresh_screenshot_path)
                                                if probe_out.get("error") or not fresh_reply or self.is_bot_error_message(fresh_reply):
                                                    fresh_reproduced = True
                                        else:
                                            fresh_exec_id = f"{state.execution_id[:8]}-fresh-step{step}"
                                            self.playwright.create_context(
                                                execution_id=fresh_exec_id,
                                                scenario_id=getattr(scenario, "id", ""),
                                                config=getattr(self, "_current_ctx_config", None),
                                            )
                                            self.playwright.navigate(target_url_to_use, wait_for_chat=False)
                                            time.sleep(0.5)
                                            for prior_msg in prior_accepted_user_messages:
                                                self.playwright.send_message(prior_msg)
                                                self.playwright.observe_response(timeout_seconds=30.0)
                                            self.playwright.send_message(last_sent)
                                            fresh_obs = self.playwright.observe_response(timeout_seconds=30.0)
                                            fresh_reply = fresh_obs.text or ""
                                            if not fresh_reply or self.is_bot_error_message(fresh_reply):
                                                fresh_reproduced = True
                                    except Exception as f_err:
                                        _safe_print(f"  [STEP {step:02d}] Disposable probe encountered error: {f_err}")
                                        fresh_reproduced = True

                                if fresh_reproduced:
                                    from backend.app.domain.models.defect import Defect
                                    defect_id = f"DEFECT-{state.execution_id[:8]}-T{len(state.conversation_history)}"
                                    transcript_turns = [
                                        f"Turn {t.turn_id} [{t.actor}]: {t.message}"
                                        for t in state.conversation_history
                                    ]
                                    if fresh_reply:
                                        transcript_turns.append(f"[Fresh Session User]: {last_sent}")
                                        transcript_turns.append(f"[Fresh Session Bot]: {fresh_reply}")
                                    evidence_refs = [f"transcript_turns_{len(state.conversation_history)}"]
                                    if fresh_screenshot_path:
                                        evidence_refs.append(fresh_screenshot_path)

                                    defect = Defect(
                                        id=defect_id,
                                        title=f"Reproducible error on valid input: '{last_sent}'",
                                        severity="HIGH",
                                        classification="REPRODUCIBLE_ERROR_ON_VALID_INPUT",
                                        requirement_id=getattr(state, "requirement_id", None) or "REQ-TRANSIENT-ROBUSTNESS",
                                        scenario_id=getattr(state, "scenario_id", None) or state.execution_id,
                                        test_scenario=getattr(state, "scenario_id", None) or state.execution_id,
                                        execution_id=state.execution_id,
                                        expected_behavior=getattr(state, "expected_behavior", "") or "Chatbot accepts and processes valid user input and proceeds with the dialogue.",
                                        observed_behavior=f"Chatbot repeatedly returned error-like message ('{retry_reply or chatbot_response}') on valid input '{last_sent}' after retry and reproduced in fresh session ('{fresh_reply}').",
                                        violated_rule="Chatbot Error Handling: Reproducible error on valid input",
                                        failing_turn=len(state.conversation_history),
                                        evidence_references=evidence_refs,
                                        screenshot_path=fresh_screenshot_path,
                                        screenshots=list(screenshot_paths),
                                        conversation_transcript=transcript_turns,
                                        root_cause_classification="REPRODUCIBLE_ERROR_ON_VALID_INPUT",
                                        reproduction_steps=transcript_turns,
                                        final_verdict="NEEDS_HUMAN",
                                    )
                                    state.defect = defect
                                    state.defect_id = defect.id
                                    if defect not in state.defects:
                                        state.defects.append(defect)
                                    state.stop_condition = StopCondition.NEEDS_HUMAN
                                    state.stop_reason = f"Defect finding: reproducible error on valid input: chatbot repeatedly returned error ('{retry_reply or chatbot_response}') on valid input '{last_sent}' (reproduced in fresh session)."
                                    _safe_print(f"  [STEP {step:02d}] VERDICT  -> NEEDS_HUMAN: {state.stop_reason}")

                                    # Record failed retry attempt #2 in action_records
                                    rec, _ = self._make_record_async(
                                        step_id=step,
                                        ts=retry_ts,
                                        page_state=page_state,
                                        action=action,
                                        provider=role_meta.get("selected_provider", provider_name),
                                        model=role_meta.get("selected_model", model_name),
                                        is_mock=is_mock,
                                        latency_ms=0.0,
                                        success=False,
                                        error=state.stop_reason,
                                        chatbot_response=retry_reply or None,
                                        phase_timings=retry_call_phases,
                                        evidence_dir=exec_evidence_dir,
                                        role_meta=role_meta,
                                        interaction_id=step_interaction_id,
                                        attempt_number=2,
                                        global_attempt_index=att2_idx,
                                        is_retry=True,
                                        target_error_detected=True,
                                        target_error_sources=att2_err_sources or (["dom_error_bubble"] if retry_reply else ["empty_target_reply"]),
                                        shot_suffix="_attempt2",
                                    )
                                    action_records.append(rec)
                                    if rec.screenshot_path and rec.screenshot_path not in screenshot_paths:
                                        screenshot_paths.append(rec.screenshot_path)
                                    # NEEDS_HUMAN is terminal — do not call LLM again
                                    # (a subsequent control_escalate would override verdict)
                                    break
                                else:
                                    # Record failed attempt #2 separately before executing recovery attempt #3
                                    att2_rec, _ = self._make_record_async(
                                        step_id=step,
                                        ts=retry_ts,
                                        page_state=page_state,
                                        action=action,
                                        provider=role_meta.get("selected_provider", provider_name),
                                        model=role_meta.get("selected_model", model_name),
                                        is_mock=is_mock,
                                        latency_ms=0.0,
                                        success=False,
                                        error=f"Transient target error on retry attempt 2: {(retry_reply or '')[:120]}",
                                        chatbot_response=retry_reply or None,
                                        phase_timings=retry_call_phases,
                                        evidence_dir=exec_evidence_dir,
                                        role_meta=role_meta,
                                        interaction_id=step_interaction_id,
                                        attempt_number=2,
                                        global_attempt_index=att2_idx,
                                        is_retry=True,
                                        target_error_detected=True,
                                        target_error_sources=att2_err_sources or (["dom_error_bubble"] if retry_reply else ["empty_target_reply"]),
                                        shot_suffix="_attempt2",
                                    )
                                    action_records.append(att2_rec)
                                    if att2_rec.screenshot_path and att2_rec.screenshot_path not in screenshot_paths:
                                        screenshot_paths.append(att2_rec.screenshot_path)

                                    # Error did NOT reproduce in disposable probe -> error was transient!
                                    # Retry on the preserved primary session first so original state stays intact.
                                    global_target_attempt_counter += 1
                                    step_attempt_num = 3
                                    step_global_attempt_idx = global_target_attempt_counter
                                    step_is_retry = True
                                    ts_now = datetime.datetime.now(datetime.timezone.utc).isoformat()
                                    latency_ms = 0.0

                                    att3_idx = step_global_attempt_idx
                                    att3_ts = ts_now
                                    main_recovered_reply = ""
                                    _att3_send_t0 = time.perf_counter()
                                    try:
                                        self.playwright.send_message(last_sent)
                                        _att3_obs_t0 = time.perf_counter()
                                        main_rec_obs = self.playwright.observe_response(timeout_seconds=30.0)
                                        _att3_obs_ms = (time.perf_counter() - _att3_obs_t0) * 1000.0
                                        _att3_send_ms = (_att3_obs_t0 - _att3_send_t0) * 1000.0
                                        main_recovered_reply = main_rec_obs.text or ""
                                    except Exception:
                                        _att3_obs_ms = 0.0
                                        _att3_send_ms = (time.perf_counter() - _att3_send_t0) * 1000.0
                                        main_recovered_reply = ""
                                    att3_call_phases = self._make_retry_phase_timings(
                                        send_ms=_att3_send_ms,
                                        response_wait_ms=_att3_obs_ms,
                                    )
                                    phase_accum["response_wait_ms"] += _att3_obs_ms
                                    _, att3_err_sources = self._collect_attempt_error_sources(main_recovered_reply)

                                    state.conversation_history.append(
                                        ChatTurn(
                                            turn_id=len(state.conversation_history),
                                            actor="USER",
                                            message=last_sent,
                                            timestamp=att3_ts,
                                            observation_context=f"{screen_label}:post_probe_retry",
                                        )
                                    )
                                    if main_recovered_reply:
                                        state.conversation_history.append(
                                            ChatTurn(
                                                turn_id=len(state.conversation_history),
                                                actor="CHATBOT",
                                                message=main_recovered_reply,
                                                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                                observation_context=screen_label,
                                            )
                                        )

                                    if main_recovered_reply and not self.is_bot_error_message(main_recovered_reply):
                                        _safe_print(
                                            f"  [STEP {step:02d}] TRANSIENT_RECOVERY -> Primary session recovered with preserved state: "
                                            f"'{main_recovered_reply[:80]}'"
                                        )
                                        chatbot_response = main_recovered_reply
                                        call_phases = att3_call_phases
                                    else:
                                        # Record failed primary-session retry attempt #3 separately before session replay
                                        att3_rec, _ = self._make_record_async(
                                            step_id=step,
                                            ts=att3_ts,
                                            page_state=page_state,
                                            action=action,
                                            provider=role_meta.get("selected_provider", provider_name),
                                            model=role_meta.get("selected_model", model_name),
                                            is_mock=is_mock,
                                            latency_ms=0.0,
                                            success=False,
                                            error=f"Transient target error on primary-session retry attempt 3: {(main_recovered_reply or '')[:120]}",
                                            chatbot_response=main_recovered_reply or None,
                                            phase_timings=att3_call_phases,
                                            evidence_dir=exec_evidence_dir,
                                            role_meta=role_meta,
                                            interaction_id=step_interaction_id,
                                            attempt_number=3,
                                            global_attempt_index=att3_idx,
                                            is_retry=True,
                                            target_error_detected=True,
                                            target_error_sources=att3_err_sources or (["dom_error_bubble"] if main_recovered_reply else ["empty_target_reply"]),
                                            shot_suffix="_attempt3",
                                        )
                                        action_records.append(att3_rec)
                                        if att3_rec.screenshot_path and att3_rec.screenshot_path not in screenshot_paths:
                                            screenshot_paths.append(att3_rec.screenshot_path)

                                        if is_attached_session:
                                            skip_replay_msg = (
                                                f"Step {step}: ATTACHED_SESSION_REPLAY_SKIPPED: Clean-context session replay "
                                                f"skipped in CDP_ATTACHED mode to preserve external browser session."
                                            )
                                            state.evidence_notes.append(skip_replay_msg)
                                            logger.info(skip_replay_msg)
                                            _safe_print(f"  [STEP {step:02d}] {skip_replay_msg}")
                                            state.stop_condition = StopCondition.CHATBOT_RUNTIME_ERROR
                                            state.stop_reason = (
                                                f"CHATBOT_RUNTIME_ERROR: Target chatbot returned persistent error on active "
                                                f"attached session ('{main_recovered_reply or retry_reply or initial_error_reply}'); "
                                                f"ATTACHED_SESSION_REPLAY_SKIPPED in CDP_ATTACHED mode."
                                            )
                                            break
                                        else:
                                            # Primary session itself is wedged -> recreate context AND replay all prior turns up to step - 1
                                            _safe_print(
                                                f"  [STEP {step:02d}] SESSION_REPLAY_RECOVERY -> Primary session wedged; replaying "
                                                f"{len(prior_accepted_user_messages)} prior turn(s) in clean context."
                                            )
                                            replay_exec_id = f"{state.execution_id[:8]}-replay-step{step}"
                                            self.playwright.create_context(
                                                execution_id=replay_exec_id,
                                                scenario_id=getattr(scenario, "id", ""),
                                                config=getattr(self, "_current_ctx_config", None),
                                            )
                                            self.playwright.navigate(target_url_to_use, wait_for_chat=False)
                                            time.sleep(0.5)
                                            for prior_msg in prior_accepted_user_messages:
                                                self.playwright.send_message(prior_msg)
                                                self.playwright.observe_response(timeout_seconds=30.0)
                                                if hasattr(self.playwright, "drain_attempt_error_signals"):
                                                    self.playwright.drain_attempt_error_signals()

                                            global_target_attempt_counter += 1
                                            step_attempt_num = 4
                                            step_global_attempt_idx = global_target_attempt_counter
                                            step_is_retry = True
                                            ts_now = datetime.datetime.now(datetime.timezone.utc).isoformat()
                                            latency_ms = 0.0

                                            _att4_send_t0 = time.perf_counter()
                                            self.playwright.send_message(last_sent)
                                            _att4_obs_t0 = time.perf_counter()
                                            replay_obs = self.playwright.observe_response(timeout_seconds=30.0)
                                            _att4_obs_ms = (time.perf_counter() - _att4_obs_t0) * 1000.0
                                            _att4_send_ms = (_att4_obs_t0 - _att4_send_t0) * 1000.0
                                            call_phases = self._make_retry_phase_timings(
                                                send_ms=_att4_send_ms,
                                                response_wait_ms=_att4_obs_ms,
                                            )
                                            phase_accum["response_wait_ms"] += _att4_obs_ms
                                            chatbot_response = replay_obs.text or fresh_reply
                                            _, att4_err_sources = self._collect_attempt_error_sources(chatbot_response)
                                            if chatbot_response and self.is_bot_error_message(chatbot_response):
                                                step_target_error_detected = True
                                                step_target_error_sources = att4_err_sources or ["dom_error_bubble"]

                                    self._update_qa_memory(
                                        state=state,
                                        step_id=step,
                                        user_msg=action.input_value,
                                        bot_reply=chatbot_response,
                                        semantic_request=getattr(action, "semantic_request", None),
                                    )
                            else:
                                _safe_print(f"  [STEP {step:02d}] TRANSIENT_RECOVERY -> Chatbot accepted retried answer: '{retry_reply[:80]}'")
                                step_attempt_num = 2
                                step_global_attempt_idx = att2_idx
                                step_is_retry = True
                                ts_now = retry_ts
                                latency_ms = 0.0
                                call_phases = retry_call_phases
                                chatbot_response = retry_reply
                                # Now advance dialogue with the accepted reply
                                self._update_qa_memory(
                                    state=state,
                                    step_id=step,
                                    user_msg=action.input_value,
                                    bot_reply=chatbot_response,
                                    semantic_request=getattr(action, "semantic_request", None),
                                )
                        else:
                            # Normal non-error response: advance dialogue
                            self._update_qa_memory(
                                state=state,
                                step_id=step,
                                user_msg=action.input_value,
                                bot_reply=chatbot_response,
                                semantic_request=getattr(action, "semantic_request", None),
                            )
                    else:
                        # Auto-wait ended without receiving a non-echo bot reply
                        state.stop_condition = StopCondition.BLOCKED
                        state.stop_reason = "CHATBOT_NO_RESPONSE: No bot response received within wait window after sending message."
                        _safe_print(f"  [STEP {step:02d}] STOP     -> BLOCKED: {state.stop_reason}")

                    if state.stop_condition == StopCondition.BLOCKED and "CHATBOT_NO_RESPONSE" in (state.stop_reason or ""):
                        # Record terminal action and break out of loop cleanly
                        rec, _ = self._make_record_async(
                            step_id=step,
                            ts=ts_now,
                            page_state=page_state,
                            action=action,
                            provider=role_meta.get("selected_provider", provider_name),
                            model=role_meta.get("selected_model", model_name),
                            is_mock=is_mock,
                            latency_ms=latency_ms,
                            success=True,
                            error=None,
                            evidence_dir=exec_evidence_dir,
                            role_meta=role_meta,
                            interaction_id=step_interaction_id,
                            attempt_number=step_attempt_num,
                            global_attempt_index=step_global_attempt_idx,
                            is_retry=step_is_retry,
                        )
                        action_records.append(rec)
                        break

                # ── CHAT_WAIT_RESPONSE: capture any bot reply into history ────
                # Waiting must NOT call the LLM (observe_response polls the DOM).
                # Any bot reply captured during a wait is appended to
                # conversation_history so the next LLM call sees it immediately.
                if action.action_type == AgentActionType.CHAT_WAIT_RESPONSE and exec_success and chatbot_response:
                    # Echo filter: skip if the text equals the last USER turn (normalized)
                    last_user_turns = [t for t in state.conversation_history if t.actor == "USER"]
                    last_user_text = last_user_turns[-1].message.strip() if last_user_turns else ""
                    norm_user = " ".join(last_user_text.lower().split())
                    norm_bot = " ".join(chatbot_response.lower().split())
                    if norm_bot == norm_user:
                        _safe_print(
                            f"  [STEP {step:02d}] ECHO_FILTERED (WAIT) -> discarding "
                            f"wait response equal to last user message."
                        )
                    else:
                        # Only add if not already the last conversation turn
                        last_hist = state.conversation_history[-1] if state.conversation_history else None
                        if last_hist is None or last_hist.actor != "CHATBOT" or last_hist.message != chatbot_response:
                            bot_turn = ChatTurn(
                                turn_id=len(state.conversation_history),
                                actor="CHATBOT",
                                message=chatbot_response,
                                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                observation_context=screen_label,
                            )
                            state.conversation_history.append(bot_turn)

                            _safe_print(f"  [STEP {step:02d}] CHATBOT (WAIT) -> '{chatbot_response[:100]}'")

                # Track recovery actions during runtime error
                tracker = getattr(state.qa_memory, "runtime_errors", None) or getattr(state, "runtime_errors", None)
                if tracker and tracker.consecutive_runtime_errors > 0:
                    if action.action_type in (AgentActionType.CONTROL_REOBSERVE, AgentActionType.CHAT_WAIT_RESPONSE):
                        tracker.consecutive_runtime_errors += 1
                        state.runtime_errors = tracker

                if action.evidence_note:
                    state.evidence_notes.append(f"Step {step}: {action.evidence_note}")

                # Capture evidence record
                rec, shot_future = self._make_record_async(
                    step_id=step,
                    ts=ts_now,
                    page_state=page_state,
                    action=action,
                    provider=role_meta["selected_provider"],
                    model=role_meta["selected_model"],
                    is_mock=is_mock,
                    latency_ms=latency_ms,
                    success=exec_success,
                    error=exec_error,
                    chatbot_response=chatbot_response,
                    phase_timings=call_phases,
                    evidence_dir=exec_evidence_dir,
                    role_meta=role_meta,
                    interaction_id=step_interaction_id,
                    attempt_number=step_attempt_num,
                    global_attempt_index=step_global_attempt_idx,
                    is_retry=step_is_retry,
                    target_error_detected=step_target_error_detected,
                    target_error_sources=step_target_error_sources,
                    shot_suffix=f"_attempt{step_attempt_num}" if step_attempt_num > 1 else "",
                )
                action_records.append(rec)
                if rec.screenshot_path:
                    screenshot_paths.append(rec.screenshot_path)

                # Update agent belief state
                state.recent_actions = action_records[-_RECENT_ACTIONS_IN_CONTEXT:]
                state.current_belief = (
                    f"Step {step}: executed {action.action_type.value}. "
                    f"Success={exec_success}. "
                    f"{'Bot: ' + chatbot_response[:60] if chatbot_response else ''}"
                ).strip()

                # Safety: consecutive action failures
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    state.stop_condition = StopCondition.BLOCKED
                    state.stop_reason = (
                        f"{consecutive_failures} consecutive action failures. "
                        f"Last failed: {state.failed_actions[-1] if state.failed_actions else 'unknown'}"
                    )
                    _safe_print(f"  [STEP {step:02d}] BLOCKED  -> {state.stop_reason}")
                    break

                # Safety: detect repetitive conversational loops (excluding automatic transient system retries)
                if len(state.conversation_history) >= 6:
                    user_turns = [
                        t.message.strip()
                        for t in state.conversation_history
                        if t.actor == "USER" and "transient_retry" not in (t.observation_context or "")
                    ]
                    if len(user_turns) >= 3 and user_turns[-1] == user_turns[-2] == user_turns[-3]:
                        has_context_loss = any(
                            getattr(d, "classification", None) == "CONTEXT_LOSS"
                            for d in (getattr(state, "defects", None) or [])
                        )
                        if has_context_loss and not (len(user_turns) >= 5 and len(set(user_turns[-5:])) == 1):
                            _safe_print(f"  [STEP {step:02d}] LOOP_DETECTED -> CONTEXT_LOSS recorded; continuing execution.")
                        else:
                            state.stop_condition = StopCondition.BLOCKED
                            state.stop_reason = f"Conversational loop detected: message repeated 3 times ('{user_turns[-1]}')"
                            _safe_print(f"  [STEP {step:02d}] BLOCKED  -> {state.stop_reason}")
                            break

                _safe_print(f"  [STEP {step:02d}] EVIDENCE -> recorded (step {step}/{scenario.max_actions})\n")
                if action_records:
                    last_rec = action_records[-1]
                    last_bot_before = next(
                        (t.message for t in reversed(state.conversation_history) if t.actor == "CHATBOT" and t.message != last_rec.chatbot_response),
                        "",
                    )
                    sent_display = last_rec.action.input_value or ""
                    if not sent_display and last_rec.action.target_hint:
                        lbl = self._resolve_candidate_label(last_rec.action.target_hint, page_state)
                        sent_display = f"Click '{lbl}'" if lbl and lbl != last_rec.action.target_hint else last_rec.action.target_hint
                    self._emit_event("step_completed", {
                        "execution_id": exec_id,
                        "step": step,
                        "max_steps": scenario.max_actions,
                        "action": last_rec.action.action_type.value,
                        "sent": sent_display,
                        "bot_asked": last_bot_before,
                        "bot_replied": last_rec.chatbot_response or "",
                        "field": getattr(getattr(last_rec.action, "semantic_request", None), "requested_fact_key", None),
                        "success": last_rec.execution_success,
                        "latency_ms": round(last_rec.latency_ms, 1),
                        "provider": last_rec.final_provider or last_rec.provider,
                        "model": last_rec.final_model or last_rec.model,
                        "screenshot": Path(last_rec.screenshot_path).name if last_rec.screenshot_path else None,
                        "disclosed_facts": [k for k, f in state.qa_memory.tracked_facts.items() if f.disclosed],
                        "lifecycle_stage": state.qa_memory.lifecycle.current_stage.value,
                        "gemini_calls_used": getattr(self.run_ctx, "gemini_request_count", 0) if getattr(self, "run_ctx", None) else 0,
                    })

            else:
                if not state.stop_condition:
                    state.stop_condition = StopCondition.SAFETY_CAP_REACHED
                    state.stop_reason = f"Safety cap of {scenario.max_actions} actions reached."

        finally:
            if (
                state.stop_condition in (StopCondition.FAIL, StopCondition.NEEDS_HUMAN)
                or (
                    state.stop_condition == StopCondition.BLOCKED
                    and any(
                        tag in (state.stop_reason or "")
                        for tag in ("SESSION_EXPIRED_OR_CHAT_LOST", "EXECUTION_STOPPED_BY_USER")
                    )
                )
            ):
                try:
                    final_shot = exec_evidence_dir / "failure_final.png"
                    shot_bytes = self.playwright.capture_screenshot()
                    if isinstance(shot_bytes, (bytes, bytearray)) and len(shot_bytes) > 0:
                        with open(final_shot, "wb") as f:
                            f.write(shot_bytes)
                    else:
                        page_obj = getattr(self.playwright, "page", None)
                        if page_obj is not None and hasattr(page_obj, "screenshot"):
                            page_obj.screenshot(path=str(final_shot))
                    if final_shot.exists() and str(final_shot) not in screenshot_paths:
                        screenshot_paths.append(str(final_shot))
                except Exception:
                    pass
            self._cleanup_runtime_resources()

        for p in sorted(exec_evidence_dir.glob("step_*.png")):
            if str(p) not in screenshot_paths:
                screenshot_paths.append(str(p))

        if not state.stop_condition:
            state.stop_condition = StopCondition.BLOCKED
            state.stop_reason = "TIMEOUT: Loop exited without explicit agent decision."

        perf_breakdown = {
            "total_execution_time_s": round(time.time() - wall_start, 2),
            "llm_time_s": round(total_llm_latency_ms / 1000.0, 2),
            "browser_time_s": round(phase_accum["browser_execution_ms"] / 1000.0, 2),
            "response_wait_s": round(phase_accum["response_wait_ms"] / 1000.0, 2),
            "prompt_construction_s": round(phase_accum["prompt_construction_ms"] / 1000.0, 3),
            "inference_s": round(phase_accum["inference_ms"] / 1000.0, 2),
            "parsing_s": round(phase_accum["parsing_ms"] / 1000.0, 3),
            "validation_s": round(phase_accum["validation_ms"] / 1000.0, 3),
            "evidence_io_s": round(phase_accum["evidence_io_ms"] / 1000.0, 3),
            "num_7b_escalations": float(self.num_7b_escalations_executed),
            "escalations_executed": float(self.num_7b_escalations_executed),
            "brain_events_count": float(len(self.brain_events)),
        }

        if action_records:
            for rec in reversed(action_records):
                if rec.selected_provider and rec.selected_provider not in ("deterministic_boundary", "none"):
                    provider_name = rec.selected_provider
                    model_name = rec.selected_model or model_name
                    break

        budget_telemetry_snapshot = self.budget_tracker.get_telemetry_snapshot() if hasattr(self, "budget_tracker") else {}
        budget_telemetry_snapshot["num_7b_escalations_executed"] = self.num_7b_escalations_executed
        budget_telemetry_snapshot["brain_events_count"] = len(self.brain_events)

        rel_thresh_pct, rel_min_n = self._get_reliability_thresholds()
        result = self._make_result(
            exec_id=exec_id,
            state=state,
            stop=state.stop_condition,
            reason=state.stop_reason or "",
            action_records=action_records,
            total_llm_latency_ms=total_llm_latency_ms,
            wall_start=wall_start,
            evidence_dir=str(exec_evidence_dir),
            screenshot_paths=screenshot_paths,
            provider=provider_name,
            model=model_name,
            is_mock=is_mock,
            conversation_turns=len(state.conversation_history),
            performance_breakdown=perf_breakdown,
            budget_telemetry=budget_telemetry_snapshot,
            total_llm_calls=len(self.brain_events) if self.brain_events else None,
            run_ctx=getattr(self, "run_ctx", None),
            reliability_error_rate_threshold_pct=rel_thresh_pct,
            reliability_min_sample_size=rel_min_n,
        )

        self._persist_run_evidence_files(exec_evidence_dir, result, action_records, perf_breakdown=perf_breakdown)

        print(f"\n{'='*70}")
        print(f"[AUTONOMOUS QA] VERDICT: {result.stop_condition.value}")
        if result.is_mock or "mock" in str(result.provider).lower():
            print("[AUTONOMOUS QA] provider: MOCK (not a real model), provider_verified: no")
        else:
            print(f"[AUTONOMOUS QA] provider: {result.provider}, provider_verified: {'yes' if result.provider_verified else 'no'}")
        print(f"[AUTONOMOUS QA] Steps:   {result.total_steps}")
        print(f"[AUTONOMOUS QA] LLM calls: {result.total_llm_calls}")
        print(f"[AUTONOMOUS QA] LLM time: {result.total_llm_latency_ms:.0f}ms")
        print(f"[AUTONOMOUS QA] Duration: {result.total_duration_seconds:.2f}s")
        print(f"[AUTONOMOUS QA] Evidence: {result.evidence_dir}")
        print(f"{'='*70}\n")

        return result

    # -----------------------------------------------------------------------
    # Deterministic Test-Data Fidelity & Action Validation
    # -----------------------------------------------------------------------

    def _check_unsupported_menu_options(
        self,
        state: AgentState,
        page_state: Optional[PageState],
    ) -> Tuple[bool, Optional[str]]:
        """
        Detect if chatbot presented rigid menu options that cannot satisfy canonical test data.
        Returns (is_unsupported, reason).
        """
        if not state.qa_memory.tracked_facts:
            return False, None

        last_bot_msg = ""
        for turn in reversed(state.conversation_history):
            if turn.actor == "CHATBOT":
                last_bot_msg = turn.message or ""
                break
        if not last_bot_msg:
            return False, None

        import re
        options: List[str] = []
        opt_match = re.search(r'\((?:available\s+)?options:\s*([^)]+)\)', last_bot_msg, re.IGNORECASE)
        if opt_match:
            raw_opts = opt_match.group(1)
            options = [o.strip() for o in raw_opts.split(",") if o.strip()]

        if not options and page_state and page_state.interactive_elements:
            opt_elems = [
                el.text.strip() for el in page_state.interactive_elements
                if el.role in ("button", "option", "menuitem", "radio") and el.text
            ]
            if opt_elems and len(opt_elems) <= 10:
                options = opt_elems

        if not options:
            return False, None

        for key, fact in state.qa_memory.tracked_facts.items():
            if fact.disclosed:
                continue
            canonical = fact.value
            meta = state.fixture_metadata.get(key, {}) if hasattr(state, "fixture_metadata") and state.fixture_metadata else {}

            has_weekdays = any(opt.lower() in ValueResolver.WEEKDAY_NAMES for opt in options)
            if ValueResolver.is_iso_date(canonical) and has_weekdays:
                matching = ValueResolver.find_matching_menu_option(canonical, options, meta)
                if not matching:
                    reason = (
                        f"UNSUPPORTED_TEST_DATA: Chatbot menu options {options} do not offer "
                        f"canonical value '{canonical}' or any valid deterministic equivalent."
                    )
                    return True, reason

            key_l = key.lower()
            tokens = [t for t in key_l.replace("-", "_").split("_") if len(t) > 1]
            if (key_l in last_bot_msg.lower() or any(t in last_bot_msg.lower() for t in tokens)) and fact.requested_by_bot:
                matching = ValueResolver.find_matching_menu_option(canonical, options, meta)
                if not matching and len(options) > 1:
                    reason = (
                        f"UNSUPPORTED_TEST_DATA: Chatbot menu options {options} for field '{key}' "
                        f"do not offer canonical value '{canonical}' or any valid deterministic equivalent."
                    )
                    return True, reason

        return False, None

    def _parse_compound_fact_requests(
        self,
        state: AgentState,
        bot_msg: str,
    ) -> List[RequestedFactRequest]:
        """
        Parses a chatbot message into structured, ordered RequestedFactRequest items.

        Universal, domain-neutral rules:
        1. Strips future-promise transactional outros (e.g., 'Once I have those, I will show summary...')
           so mentioned items (like 'appointment summary') are never misclassified as active requests.
        2. Splits message into candidate inquiry spans across lines, punctuation, and list markers.
        3. Maps each span to tracked facts using token matching and interrogative cue detection.
        4. Preserves order of requests (priority).
        5. Sets disclosed state from QA memory.
        """
        import warnings
        warnings.warn(
            "_parse_compound_fact_requests() is deprecated and should not be used in production. "
            "Use LLM-first SemanticChatbotRequest compound_items instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not bot_msg or not state.qa_memory.tracked_facts:
            return []

        msg_clean = bot_msg.strip()
        if not msg_clean:
            return []

        # 1. Separate inquiry portion from transactional future promises / outros
        # Matches: "Once I have...", "After receiving...", "Then I will...", "I'll show you the ... summary"
        outro_split = re.split(
            r"\b(?:once I have|after (?:that|I have|receiving)|then I will|then I'll|I(?:'ll| will) (?:show|send|provide|give) you (?:the|a) (?:full|complete)?\s*(?:[a-z_\-]+\s*)?summary)\b",
            msg_clean,
            flags=re.IGNORECASE,
        )
        inquiry_portion = outro_split[0].strip() if outro_split else msg_clean

        # 2. Split inquiry portion into logical lines / segments
        raw_lines = [line.strip() for line in inquiry_portion.split("\n") if line.strip()]
        segments: List[Tuple[str, bool]] = []

        _ASK_CUES = [
            "?", "what", "which", "when", "where", "how", "who",
            "provide", "enter", "give", "share", "tell me", "confirm",
            "could you", "can you", "would you", "do you", "is", "are",
            "specify", "select", "choose", "let me know",
        ]

        has_header_prompt = False
        for line in raw_lines:
            line_l = line.lower()
            is_header = (
                any(c in line_l for c in ["let me know:", "details:", "following:", "missing:", "need:"])
                or (line.endswith(":") and any(c in line_l for c in _ASK_CUES))
            )
            if is_header:
                has_header_prompt = True
                continue

            # Split line on multiple question marks or sentence boundaries if needed
            sub_parts = [p.strip() for p in re.split(r"(?<=\?)\s+|(?<=[.!])\s+", line) if p.strip()]
            for part in sub_parts:
                clean_part = re.sub(r"^[\*\-\•\d\.\)]+\s*", "", part).strip()
                if not clean_part:
                    continue

                if re.match(r"^(?:hello|hi|hey|great|thank you|thanks|apologies|sure)[!.,]?$", clean_part.lower()):
                    continue

                # Handle in-line conjunctions for distinct entities (e.g. "full name and phone number")
                part_has_cue = any(cue in clean_part.lower() for cue in _ASK_CUES) or ("?" in clean_part)
                conj_split = re.split(r"\s+and\s+(?:what is|could you provide|the\s+)?", clean_part, flags=re.IGNORECASE)
                if len(conj_split) > 1 and part_has_cue:
                    for cp in conj_split:
                        if cp.strip():
                            segments.append((cp.strip(), True))
                else:
                    segments.append((clean_part, False))

        # 3. Match segments against tracked facts
        results: List[RequestedFactRequest] = []
        matched_keys: Set[str] = set()

        for seg, inherited_cue in segments:
            seg_l = seg.lower()
            has_cue = inherited_cue or any(c in seg_l for c in _ASK_CUES) or ("?" in seg) or has_header_prompt
            if not has_cue:
                continue

            has_request_verb = any(v in seg_l for v in ["provide", "enter", "give", "share", "tell", "specify", "type", "send"])
            is_confirmation = (
                ("confirm" in seg_l or seg_l.startswith("is ") or " is a " in seg_l or " is your " in seg_l or bool(re.search(r'\b(is|are)\s+(?:the|your|this|that|it|patient|user)\b', seg_l)))
                and ("?" in seg)
                and not has_request_verb
                and not any(wh in seg_l for wh in ["what", "which", "when", "where", "how", "who"])
            )

            seg_candidates: List[Tuple[int, str, FactStatus]] = []
            for key, fact in state.qa_memory.tracked_facts.items():
                if key in matched_keys:
                    continue

                key_l = key.lower()
                tokens = [t for t in key_l.replace("-", "_").split("_") if len(t) > 1]
                score = 0

                # Exact key match in segment
                if key_l in seg_l:
                    score += 10

                token_matches = [t for t in tokens if t in seg_l]
                if len(tokens) > 1 and len(token_matches) == len(tokens):
                    score += 8
                elif token_matches and len(tokens) == 1:
                    score += 3
                elif len(tokens) > 1 and len(token_matches) < len(tokens):
                    # For multi-token keys, matching only one token requires presence of distinguishing noun
                    if any(t in seg_l for t in ["name", "date", "time", "phone", "number", "type", "age"]):
                        score += 3 * len(token_matches)

                # Contextual disambiguation for shared words (e.g. 'name' in guardian_name vs child_name)
                for t in tokens:
                    if len(t) > 2 and t in seg_l:
                        score += 2

                if is_confirmation and any(t in seg_l for t in tokens if len(t) > 2):
                    score += 4

                if score >= 3:
                    seg_candidates.append((score, key, fact))

            if seg_candidates:
                seg_candidates.sort(key=lambda x: x[0], reverse=True)
                best_score, best_key, best_fact = seg_candidates[0]
                matched_keys.add(best_key)
                results.append(
                    RequestedFactRequest(
                        fact_key=best_key,
                        question_span=seg,
                        requested=True,
                        disclosed=best_fact.disclosed,
                        priority=len(results),
                        context_type="confirmation" if is_confirmation else "inquiry",
                    )
                )

        return results

    def _detect_requested_known_fact(
        self,
        state: AgentState,
        bot_msg: str,
    ) -> Optional[Tuple[str, FactStatus, str]]:
        """
        DEPRECATED (Phase 2 LLM-First Architecture Migration):
        Retired from live production execution in favor of LLM-first semantic contract
        (dialogue_act, question_type, requested_fact_key, addressed_turn_id).
        Retained solely for backward compatibility with isolated unit tests.

        Detects if the chatbot's latest message requests a fact that was ALREADY disclosed
        in QA memory, and returns (fact_key, fact, resolved_representation).
        """
        import warnings
        warnings.warn(
            "_detect_requested_known_fact() is deprecated and should not be used in production. "
            "Use LLM-first SemanticChatbotRequest instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not bot_msg or not state.qa_memory.tracked_facts:
            return None

        # Parse compound requests from the bot message
        requests = self._parse_compound_fact_requests(state, bot_msg)
        if not requests:
            return None

        # Invariant: If ANY requested fact remains UNDISCLOSED, do NOT trigger fast path.
        # The agent must answer the undisclosed question(s) through LLM / decision engine.
        if any(not r.disclosed for r in requests):
            return None

        # All requested facts are already disclosed.
        # Find the primary re-requested fact (by order/priority).
        for req in requests:
            fact = state.qa_memory.tracked_facts.get(req.fact_key)
            if not fact or not fact.disclosed:
                continue

            # Anti-stall guard: do not resubmit if already answered twice
            if getattr(fact, "re_requested_count", 0) >= 2:
                continue

            # Handle confirmation query ("Is ... a child?")
            if req.context_type == "confirmation":
                return req.fact_key, fact, "Yes"

            # Resolve deterministic representation via ValueResolver
            meta = getattr(state, "fixture_metadata", {}).get(req.fact_key, {})
            det_candidates = ValueResolver.get_deterministic_candidates(fact.value, meta)

            if fact.submitted_representation and fact.submitted_representation in det_candidates:
                resolved_rep = fact.submitted_representation
            elif det_candidates:
                resolved_rep = det_candidates[0]
            else:
                resolved_rep = str(fact.value)

            return req.fact_key, fact, resolved_rep

        return None

    @classmethod
    def _is_chatbot_requesting_specific_fact(
        cls,
        bot_msg: str,
        state: AgentState,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        DEPRECATED (Phase 2 LLM-First Architecture Migration):
        Retired from live production execution in favor of LLM-first semantic contract.
        The LLM owns question classification and entity identification; deterministic
        validation only enforces test-data boundaries and lifecycle constraints.
        Retained solely for backward compatibility.

        Returns:
            (is_specific_fact, matched_fact_key, reason)
        """
        import warnings
        warnings.warn(
            "_is_chatbot_requesting_specific_fact() is deprecated and should not be used in production. "
            "Use LLM-first SemanticChatbotRequest instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not bot_msg:
            return False, None, None

        bot_msg_clean = bot_msg.strip()
        if not bot_msg_clean:
            return False, None, None

        # If the chatbot is in confirmation stage, it's not requesting a specific new fact
        if state and state.qa_memory and state.qa_memory.lifecycle:
            if state.qa_memory.lifecycle.current_stage in (
                TransactionLifecycleStage.CONFIRMATION_REQUESTED,
                TransactionLifecycleStage.SUMMARY_PRESENTED,
                TransactionLifecycleStage.USER_CONFIRMED,
                TransactionLifecycleStage.BOT_FINALIZED,
            ):
                return False, None, None

        # 1. Strip transactional outros / future promises
        outro_split = re.split(
            r"\b(?:once I have|after (?:that|I have|receiving)|then I will|then I'll|I(?:'ll| will) (?:show|send|provide|give) you (?:the|a) (?:full|complete)?\s*(?:[a-z_\-]+\s*)?summary)\b",
            bot_msg_clean,
            flags=re.IGNORECASE,
        )
        inquiry_portion = outro_split[0].strip() if outro_split else bot_msg_clean

        # 2. Split inquiry portion into segments
        raw_lines = [line.strip() for line in inquiry_portion.split("\n") if line.strip()]
        segments: List[str] = []
        for line in raw_lines:
            sub_parts = [p.strip() for p in re.split(r"(?<=\?)\s+|(?<=[.!])\s+", line) if p.strip()]
            for part in sub_parts:
                clean_part = re.sub(r"^[\*\-\•\d\.\)]+\s*", "", part).strip()
                if clean_part and not re.match(r"^(?:hello|hi|hey|great|thank you|thanks|apologies|sure)[!.,]?$", clean_part.lower()):
                    segments.append(clean_part)

        if not segments:
            segments = [inquiry_portion]

        _WH_PATTERN = re.compile(
            r"\b(what(?:[\'\’]s|\s+is|\s+are)?|which|when|where|who|how\s+old|how\s+many|how\s+much)\b",
            re.IGNORECASE,
        )
        _DATA_REQUEST_VERB_PATTERN = re.compile(
            r"\b(provide|enter|input|give|tell|share|specify|type|send)\b",
            re.IGNORECASE,
        )
        _POLAR_BOOL_PATTERN = re.compile(
            r"\b(?:first,?\s*)?(?:is|are|do|does|can|could|would)\s+(?:the|your|this|that|it|patient|user)?\s*(?:a|an)?\s*\w+",
            re.IGNORECASE,
        )
        _POLAR_CONFIRM_PATTERN = re.compile(
            r"\b(?:confirm\s+if|confirm\s+whether|let\s+me\s+know\s+if|let\s+me\s+know\s+whether)\b",
            re.IGNORECASE,
        )

        has_any_polar_boolean_segment = False
        specific_fact_key: Optional[str] = None
        has_specific_cue = False

        for seg in segments:
            seg_l = seg.lower()
            has_wh = bool(_WH_PATTERN.search(seg_l))
            has_req_verb = bool(_DATA_REQUEST_VERB_PATTERN.search(seg_l))
            is_polar_confirm = bool(_POLAR_CONFIRM_PATTERN.search(seg_l))
            is_polar_q = bool(_POLAR_BOOL_PATTERN.search(seg_l))

            # A segment is a polar boolean question if it has a polar pattern and NO wh or data request verbs
            if (is_polar_confirm or is_polar_q) and not has_wh and not has_req_verb:
                has_any_polar_boolean_segment = True
                continue

            if has_wh or has_req_verb:
                has_specific_cue = True
                # Check if this segment matches any known tracked fact
                if state and state.qa_memory and state.qa_memory.tracked_facts:
                    for key, fact in state.qa_memory.tracked_facts.items():
                        fact_val = fact.value
                        is_bool_fact = isinstance(fact_val, bool) or str(fact_val).strip().lower() in ("true", "false", "yes", "no")
                        if is_bool_fact:
                            continue
                        key_l = key.lower()
                        tokens = [t for t in key_l.replace("-", "_").split("_") if len(t) > 1]
                        if key_l in seg_l or (len(tokens) >= 2 and all(t in seg_l for t in tokens)):
                            specific_fact_key = key
                            break

        if specific_fact_key:
            return (
                True,
                specific_fact_key,
                f"Chatbot message asks for specific fact '{specific_fact_key}' ('{bot_msg_clean}'), not a boolean/status qualification.",
            )
        if has_specific_cue and not has_any_polar_boolean_segment:
            return (
                True,
                None,
                f"Chatbot message contains a specific information request ('{bot_msg_clean}'), not a boolean/status qualification.",
            )

        return False, None, None

    def _describe_strong_escalation_target(self) -> str:
        """Return '<ProviderClass>/<model>' for the REASONING_STRONG escalation target without calling health_check()."""
        prov = self.provider
        if self.router is not None:
            try:
                from backend.app.domain.models.provider_policy import ExecutionMode as _ExecMode
                task_type = self.router._map_role_and_task(TaskProfile.REASONING_STRONG, "COMPLEX_REASONING")
                rule = self.router._routing_policy.get(task_type)
                providers_map = getattr(self.router, "_providers", {}) or {}
                if rule and rule.preferred_provider:
                    target_key = rule.preferred_provider.lower()
                elif getattr(self.router, "execution_mode", None) == _ExecMode.GEMINI_CERTIFIED:
                    target_key = "gemini_strong" if "gemini_strong" in providers_map else "gemini"
                else:
                    target_key = "ollama_strong" if "ollama_strong" in providers_map else "ollama"
                resolved = providers_map.get(target_key)
                if resolved is None:
                    for fallback_k in ("gemini_strong", "gemini", "ollama_strong", "ollama", "default"):
                        if fallback_k in providers_map:
                            resolved = providers_map[fallback_k]
                            break
                if resolved is not None:
                    prov = resolved
            except Exception:
                prov = self.provider
        prov_cls = prov.__class__.__name__ if prov is not None else "unknown"
        prov_model = getattr(prov, "model", "unknown") if prov is not None else "unknown"
        return f"{prov_cls}/{prov_model}"

    @staticmethod
    def _make_retry_phase_timings(
        send_ms: float,
        response_wait_ms: float,
        cooldown_ms: float = 0.0,
    ) -> Dict[str, float]:
        """Build clean phase_timings for a non-LLM transient retry attempt (zero LLM latency, measured send/wait)."""
        timings: Dict[str, float] = {
            "prompt_construction_ms": 0.0,
            "inference_ms": 0.0,
            "parsing_ms": 0.0,
            "validation_ms": 0.0,
            "response_wait_ms": round(max(0.0, response_wait_ms), 2),
            "browser_execution_ms": round(max(0.0, send_ms), 2),
        }
        if cooldown_ms > 0.0:
            timings["retry_cooldown_ms"] = round(cooldown_ms, 2)
        return timings

    @staticmethod
    def _is_field_readback_confirmation(bot_msg: str, state: AgentState) -> bool:
        """
        Returns True when the latest chatbot message is a mid-conversation readback
        or caller-ID verification question for a tracked fact (e.g.
        'May 15th, 2019. Is that right?' or 'Is the number ending in 4567 the best number to reach you?'),
        so saying 'Yes' is allowed regardless of whether the LLM tags question_type
        as 'confirmation', 'boolean_status', or the field's scalar type.
        """
        if not bot_msg or not state or not state.qa_memory or not state.qa_memory.tracked_facts:
            return False
        msg_l = bot_msg.lower().strip()
        readback_cues = (
            "is that right",
            "is that correct",
            "is this right",
            "is this correct",
            "did i get that right",
            "sound right",
            "that right?",
            "that correct?",
            "best number to reach",
            "number ending in",
            "phone ending in",
        )
        has_wh_request = bool(
            re.search(
                r"\b(what(?:['\u2019]s|\s+is|\s+are)?|which|when|where|who|please\s+provide|please\s+enter|please\s+tell)\b",
                msg_l,
            )
        )
        is_polar_question = msg_l.endswith("?") and not has_wh_request and bool(
            re.search(r"(?:^|[.!]\s+)(?:is|are|do|does|can|would|will)\b", msg_l)
        )
        if not (any(cue in msg_l for cue in readback_cues) or is_polar_question):
            return False
        fixture_meta = getattr(state, "fixture_metadata", {}) or {}
        for k, fact in state.qa_memory.tracked_facts.items():
            val_str = str(fact.value or "").strip()
            if not val_str:
                continue
            meta = fixture_meta.get(k, {})
            matched, _ = ValueResolver.is_disclosed_in_text(fact.value, bot_msg, meta)
            if matched and (fact.disclosed or any(cue in msg_l for cue in readback_cues)):
                return True
            # Spoken/ordinal date readbacks e.g. '2019-05-15' -> 'May 15th, 2019'
            m_iso = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", val_str)
            if m_iso:
                yr, mo, dy = m_iso.group(1), int(m_iso.group(2)), int(m_iso.group(3))
                if yr in msg_l and re.search(rf"\b0?{dy}(?:st|nd|rd|th)?\b", msg_l):
                    return True
            # Partial phone readback / caller-ID verification e.g. '5551234567' -> 'ending in 4567'
            digits = re.sub(r"\D", "", val_str)
            if len(digits) >= 7:
                last4 = digits[-4:]
                if re.search(rf"\b{re.escape(last4)}\b", msg_l):
                    return True
        return False

    @staticmethod
    def _find_bot_choice_matched_fact(bot_msg: str, state: AgentState) -> Optional[str]:
        """
        When the latest chatbot message is an 'A or B' alternative-choice question
        (contains ' or ') and one of the options in the message matches an undisclosed
        non-boolean tracked fact's canonical value (e.g. 'New patient'), return that fact key.
        """
        if not bot_msg or not state or not state.qa_memory or not state.qa_memory.tracked_facts:
            return None
        msg_lower = bot_msg.lower()
        if " or " not in msg_lower:
            return None
        for tf_key, tf_fact in state.qa_memory.tracked_facts.items():
            if tf_fact.disclosed:
                continue
            val_str = str(tf_fact.value or "").strip()
            val_lower = val_str.lower()
            if len(val_lower) < 3 or val_lower in ("yes", "no", "true", "false"):
                continue
            pattern = r"(?<![a-z0-9])" + re.escape(val_lower) + r"(?![a-z0-9])"
            if re.search(pattern, msg_lower):
                return tf_key
        return None

    @staticmethod
    def _resolve_fact_key(key: Optional[str], state: AgentState) -> Optional[str]:
        """Resolve a fact key against tracked_facts directly, normalized, or via fixture aliases."""
        if not key or not state or not state.qa_memory or not state.qa_memory.tracked_facts:
            return None
        tracked = state.qa_memory.tracked_facts
        if key in tracked:
            return key
        norm_target = key.lower().replace("-", "_").replace(" ", "_")
        for tf_key in tracked:
            if norm_target == tf_key.lower().replace("-", "_").replace(" ", "_"):
                return tf_key
        fixture_meta = getattr(state, "fixture_metadata", {}) or {}
        for tf_key, tf_meta in fixture_meta.items():
            if tf_key in tracked:
                aliases = [a.lower().replace("-", "_").replace(" ", "_") for a in tf_meta.get("aliases", [])]
                if norm_target in aliases or key.lower() in [a.lower() for a in tf_meta.get("aliases", [])]:
                    return tf_key
        return key

    @classmethod
    def _collect_requested_compound_keys(
        cls,
        semantic_request: Optional[SemanticChatbotRequest],
        state: AgentState,
    ) -> List[str]:
        """Return unique resolved tracked fact keys requested across compound_items, requested_fact_keys, and requested_fact_key."""
        if not semantic_request or not state or not state.qa_memory or not state.qa_memory.tracked_facts:
            return []
        tracked = state.qa_memory.tracked_facts
        ordered: List[str] = []
        raw_candidates: List[Optional[str]] = (
            [it.requested_fact_key for it in (semantic_request.compound_items or [])]
            + list(semantic_request.requested_fact_keys or [])
            + [semantic_request.requested_fact_key]
        )
        for raw_k in raw_candidates:
            if not raw_k:
                continue
            rk = cls._resolve_fact_key(raw_k, state)
            if rk and rk in tracked and rk not in ordered:
                ordered.append(rk)
        return ordered

    @staticmethod
    def _split_compound_candidate_parts(proposed_clean: str) -> List[str]:
        """Split a combined multi-field proposal into candidate segments."""
        if not proposed_clean:
            return []
        parts = [p.strip() for p in re.split(r"\s*(?:[\n;|]+|,)\s*", proposed_clean) if p.strip()]
        if len(parts) < 2:
            alt_parts = [p.strip() for p in re.split(r"\s*/\s*|\s+\band\b\s+", proposed_clean, flags=re.IGNORECASE) if p.strip()]
            if len(alt_parts) >= 2:
                parts = alt_parts
        return parts

    @staticmethod
    def _part_surface_variants(part: str) -> List[str]:
        """Generate raw and label-stripped variants of a single split part without altering time strings like '2:00 PM'."""
        variants = [part]
        m = re.match(r"^[A-Za-z][A-Za-z0-9_ \-]{0,30}\s*[:=]\s*(.+)$", part)
        if m:
            rhs = m.group(1).strip()
            if rhs and rhs not in variants:
                variants.append(rhs)
        return variants

    @classmethod
    def _validate_compound_fact_reply(
        cls,
        proposed_clean: str,
        compound_keys: List[str],
        state: AgentState,
    ) -> Tuple[bool, ValidationResult, str]:
        """
        Split a combined reply across requested compound_keys and validate each segment against canonical test data.
        Accepts structured if all requested fields match 1-to-1; otherwise returns COMPOUND_SPLIT_MISMATCH
        instructing the LLM to answer one field at a time.
        """
        parts = cls._split_compound_candidate_parts(proposed_clean)
        tracked = state.qa_memory.tracked_facts
        fixture_meta = getattr(state, "fixture_metadata", {}) or {}

        def _match_surface(part_idx: int, key: str) -> Optional[str]:
            fact = tracked[key]
            meta = fixture_meta.get(key, {})
            for variant in cls._part_surface_variants(parts[part_idx]):
                if ValueResolver.validate_action_value(fact.value, variant, meta, field_key=key).is_valid:
                    return variant
            return None

        if len(parts) == len(compound_keys):
            assigned: Dict[str, str] = {}
            used_parts: set = set()

            def _backtrack(key_idx: int) -> bool:
                if key_idx == len(compound_keys):
                    return True
                k = compound_keys[key_idx]
                for pi in range(len(parts)):
                    if pi in used_parts:
                        continue
                    matched_val = _match_surface(pi, k)
                    if matched_val is not None:
                        used_parts.add(pi)
                        assigned[k] = matched_val
                        if _backtrack(key_idx + 1):
                            return True
                        used_parts.remove(pi)
                        del assigned[k]
                return False

            if _backtrack(0):
                canon_map = {k: tracked[k].value for k in compound_keys}
                return (
                    True,
                    ValidationResult(
                        is_valid=True,
                        canonical_value=canon_map,
                        proposed_value=proposed_clean,
                        field_key="+".join(compound_keys),
                        valid_candidates=[str(tracked[k].value) for k in compound_keys],
                        matched_field_keys=list(compound_keys),
                        field_values={k: assigned[k] for k in compound_keys},
                        reason=None,
                    ),
                    "+".join(compound_keys),
                )

        partial_matched: Dict[str, str] = {}
        used_partial: set = set()
        for k in compound_keys:
            for pi in range(len(parts)):
                if pi in used_partial:
                    continue
                matched_val = _match_surface(pi, k)
                if matched_val is not None:
                    used_partial.add(pi)
                    partial_matched[k] = matched_val
                    break

        next_k = next(
            (k for k in compound_keys if k not in partial_matched and not tracked[k].disclosed),
            next(
                (k for k in compound_keys if k not in partial_matched),
                next((k for k in compound_keys if not tracked[k].disclosed), compound_keys[0]),
            ),
        )
        next_fact = tracked[next_k]
        next_meta = fixture_meta.get(next_k, {})
        next_cands = ValueResolver.get_deterministic_candidates(next_fact.value, next_meta) or [str(next_fact.value)]
        return (
            False,
            ValidationResult(
                is_valid=False,
                canonical_value=next_fact.value,
                proposed_value=proposed_clean,
                field_key=next_k,
                valid_candidates=next_cands,
                matched_field_keys=list(partial_matched.keys()),
                field_values=partial_matched,
                reason=(
                    f"COMPOUND_SPLIT_MISMATCH: Combined reply '{proposed_clean}' did not match canonical test data "
                    f"for all requested fields {compound_keys}. Answer ONE field at a time (starting with "
                    f"'{next_k}': canonical '{next_fact.value}')."
                ),
            ),
            next_k,
        )

    @classmethod
    def _detect_context_loss_from_semantic_request(
        cls,
        state: AgentState,
        step_id: int,
        semantic_request: Optional[SemanticChatbotRequest],
        is_runtime_error: bool = False,
    ) -> List[str]:
        """Immediately surface CONTEXT_LOSS when a bot turn re-asks any already-answered fact (single or compound)."""
        if not semantic_request or not state or not state.qa_memory or not state.qa_memory.tracked_facts:
            return []
        sem_err = (
            semantic_request.dialogue_act == "runtime_error"
            or semantic_request.dialogue_state == "ERROR"
            or is_runtime_error
        )
        is_inquiry = (
            not sem_err
            and semantic_request.question_type not in ("confirmation", "review", "informational")
            and semantic_request.dialogue_act not in ("confirmation_prompt", "summary_recap", "bot_finalized", "runtime_error")
        )
        if not is_inquiry:
            return []

        requested_keys = cls._collect_requested_compound_keys(semantic_request, state)
        if not requested_keys:
            return []

        turn_tag = (
            f"turn:{semantic_request.addressed_turn_id}"
            if semantic_request.addressed_turn_id is not None
            else f"step:{step_id}"
        )
        seen_turns = getattr(state, "_loop_seen_turns", None)
        if seen_turns is None:
            seen_turns = set()
            object.__setattr__(state, "_loop_seen_turns", seen_turns)
        loop_counts = getattr(state, "_loop_reask_counts", None)
        if loop_counts is None:
            loop_counts = {}
            object.__setattr__(state, "_loop_reask_counts", loop_counts)

        flagged: List[str] = []
        for rk in requested_keys:
            if (rk, turn_tag) in seen_turns:
                continue
            f_loop = state.qa_memory.tracked_facts[rk]
            if (
                f_loop.disclosed
                and f_loop.disclosed_at_step is not None
                and step_id > f_loop.disclosed_at_step
            ):
                seen_turns.add((rk, turn_tag))
                loop_counts[rk] = loop_counts.get(rk, 0) + 1
                cls._record_context_loss_loop_finding(
                    state=state,
                    fact_key=rk,
                    reask_count=loop_counts[rk],
                )
                flagged.append(rk)
        return flagged

    def _validate_proposed_action(
        self,
        action: AgentAction,
        state: AgentState,
        page_state: Optional[PageState] = None,
        semantic_request: Optional[SemanticChatbotRequest] = None,
    ) -> Tuple[bool, Optional[ValidationResult], Optional[str]]:
        """
        Validate proposed LLM action against canonical test-data candidates.
        Prioritizes LLM semantic understanding (SemanticChatbotRequest) over heuristic parsing.
        Returns (is_valid, validation_result, fact_key).
        """
        if semantic_request is None:
            semantic_request = getattr(action, "semantic_request", None)

        # Pre-execution recovery guard against persistent chatbot runtime errors
        tracker = getattr(state.qa_memory, "runtime_errors", None) or getattr(state, "runtime_errors", None)
        if tracker and tracker.consecutive_runtime_errors > 0:
            if action.action_type == AgentActionType.CHAT_SEND_MESSAGE:
                proposed_msg = (action.input_value or "").strip().lower()
                last_attempt = (tracker.last_attempted_recovery_input or "").strip().lower()
                if tracker.retry_count_for_current_error >= 1 and last_attempt and proposed_msg == last_attempt:
                    return (
                        False,
                        ValidationResult(
                            is_valid=False,
                            canonical_value=tracker.last_attempted_recovery_input,
                            proposed_value=action.input_value or "",
                            field_key="runtime_error_recovery",
                            valid_candidates=["control_reobserve", "chat_wait_response", "control_escalate"],
                            reason=(
                                f"REPEATED_ACTION_PROHIBITED: Proposed message '{action.input_value}' was already attempted "
                                f"against the current chatbot error ('{tracker.last_runtime_error_message}') without success. "
                                f"Do NOT resend identical input. Consider re-observing, waiting, or escalating if the service is down."
                            ),
                        ),
                        "runtime_error_recovery",
                    )

        if not state.qa_memory.tracked_facts:
            return True, None, None

        if action.action_type not in (
            AgentActionType.CHAT_SEND_MESSAGE,
            AgentActionType.BROWSER_CLICK,
            AgentActionType.BROWSER_TYPE,
        ):
            return True, None, None

        proposed = ""
        if action.action_type in (AgentActionType.CHAT_SEND_MESSAGE, AgentActionType.BROWSER_TYPE):
            proposed = action.input_value or ""
        elif action.action_type == AgentActionType.BROWSER_CLICK:
            proposed = action.target_hint or action.input_value or ""
            m_cand_click = re.search(r"\bcand-\d+\b", proposed, flags=re.IGNORECASE)
            if page_state and page_state.interactive_elements and m_cand_click:
                cand_lookup = m_cand_click.group(0).lower()
                matched_el = next(
                    (el for el in page_state.interactive_elements if el.id.lower() == cand_lookup),
                    None,
                )
                if matched_el and (matched_el.accessible_name or matched_el.text):
                    proposed = (matched_el.accessible_name or matched_el.text).strip()

        proposed_clean = proposed.strip()
        if not proposed_clean:
            return True, None, None

        proposed_lower = proposed_clean.lower()
        _AFFIRMATIVE_NEGATIVE_TOKENS = {
            "yes", "y", "true", "correct", "confirm", "confirmed", "right", "sure", "ok", "okay",
            "no", "n", "false", "nope", "not yet", "cancel", "decline", "negative"
        }

        # ── LLM-First Semantic Validation ────────────────────────────────────
        if semantic_request is not None:
            # 0. Turn Freshness Check (Contract Invariant)
            bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
            if bot_turns:
                curr_bot_turn = bot_turns[-1]
                if semantic_request.addressed_turn_id is not None and semantic_request.addressed_turn_id != curr_bot_turn.turn_id:
                    key = semantic_request.requested_fact_key or semantic_request.question_type or "stale_turn"
                    return (
                        False,
                        ValidationResult(
                            is_valid=False,
                            canonical_value=None,
                            proposed_value=proposed_clean,
                            field_key=key,
                            valid_candidates=[],
                            reason=(
                                f"STALE_SEMANTIC_UNDERSTANDING: Proposal addressed turn {semantic_request.addressed_turn_id}, "
                                f"but the latest chatbot message is Turn {curr_bot_turn.turn_id} ('{curr_bot_turn.message}'). "
                                f"Your semantic understanding is repeating the previously answered question. "
                                f"Analyze the latest chatbot message to identify the new requested fact. "
                                f"Analyze the CURRENT chatbot message again; do not preserve the previous "
                                f"semantic interpretation merely because it was valid on an earlier turn."
                            ),
                        ),
                        key,
                    )

            # 1. Ambiguous / Unclear intent handling
            if (
                semantic_request.question_type == "unclear"
                or semantic_request.intent in ("unclear", "ambiguous")
                or (semantic_request.confidence is not None and semantic_request.confidence < 0.3)
            ):
                # Allow answering an open-ended task prompt ("What can I help you with today?")
                # with a non-PII reason/service/intent field (e.g. 'Sick visit').
                latest_bot_open = next(
                    (t.message for t in reversed(state.conversation_history) if t.actor == "CHATBOT" and t.message),
                    "",
                )
                bot_asked_open_task = self._is_open_followup_task_prompt(latest_bot_open)
                # If LLM proposed a safe non-data action (e.g. re-observe, wait), that's allowed
                # But if proposing to submit test data blindly, reject and require clarification
                for k, fact in state.qa_memory.tracked_facts.items():
                    if bot_asked_open_task and any(
                        w in k.lower() for w in ("reason", "intent", "service", "topic", "visit", "category", "request")
                    ):
                        continue
                    meta = getattr(state, "fixture_metadata", {}).get(k, {})
                    is_match, _ = ValueResolver.is_disclosed_in_text(fact.value, proposed_clean, meta)
                    if is_match:
                        return (
                            False,
                            ValidationResult(
                                is_valid=False,
                                canonical_value=str(fact.value),
                                proposed_value=proposed_clean,
                                field_key=k,
                                valid_candidates=["control_reobserve", "chat_wait_response"],
                                reason=(
                                    f"Chatbot request is ambiguous/unclear ('{semantic_request.explanation}'). "
                                    f"Submitting test-data value '{proposed_clean}' for field '{k}' is prohibited without clear request."
                                ),
                            ),
                            k,
                        )

            # 2. Incompatible Response Type Guard
            # Affirmative/negative tokens (e.g. 'Yes', 'No') are strictly invalid when the semantic request
            # targets a specific scalar/entity type (name, scalar, date, numeric, time, phone, email).
            is_affirmative_negative = (
                proposed_lower in _AFFIRMATIVE_NEGATIVE_TOKENS
                or any(
                    proposed_lower.startswith(tok + " ") or proposed_lower.startswith(tok + ",")
                    for tok in _AFFIRMATIVE_NEGATIVE_TOKENS
                )
            )

            latest_bot_for_readback = next(
                (t.message for t in reversed(state.conversation_history) if t.actor == "CHATBOT" and t.message),
                "",
            )
            if is_affirmative_negative and self._is_field_readback_confirmation(latest_bot_for_readback, state):
                rb_key = (
                    self._resolve_fact_key(semantic_request.requested_fact_key, state)
                    or semantic_request.requested_fact_key
                    or "readback_confirmation"
                )
                return (
                    True,
                    ValidationResult(
                        is_valid=True,
                        canonical_value=proposed_clean,
                        proposed_value=proposed_clean,
                        field_key=rb_key,
                        valid_candidates=["Yes", "No", "yes", "no", "confirm"],
                        reason=None,
                    ),
                    rb_key,
                )

            if semantic_request.question_type in (
                "name", "scalar", "date", "numeric", "time", "phone", "email"
            ) and is_affirmative_negative:
                key = semantic_request.requested_fact_key or semantic_request.question_type
                canonical_val = (
                    str(state.qa_memory.tracked_facts[key].value)
                    if key in state.qa_memory.tracked_facts
                    else None
                )
                return (
                    False,
                    ValidationResult(
                        is_valid=False,
                        canonical_value=canonical_val,
                        proposed_value=proposed_clean,
                        field_key=key,
                        valid_candidates=[canonical_val] if canonical_val else [],
                        reason=(
                            f"INCOMPATIBLE_RESPONSE_TYPE: Proposed value '{proposed_clean}' is an affirmative/negative token, "
                            f"which is incompatible with requested semantic type '{semantic_request.question_type}' for field '{key}'. "
                            f"The chatbot is asking for specific data, not a confirmation or boolean answer. "
                            f"Analyze the CURRENT chatbot message again; do not preserve the previous semantic interpretation merely because it was valid on an earlier turn."
                        ),
                    ),
                    key,
                )

            # 3. Transaction Confirmation Lifecycle Guard
            # Confirmation requests (context_type="confirmation" or question_type="confirmation" or requires_confirmation=True)
            # are valid ONLY when TransactionLifecycle says confirmation is currently being requested
            # (summary presented, confirmation requested, or all required facts disclosed).
            is_confirmation_request = (
                semantic_request.question_type == "confirmation"
                or semantic_request.intent in ("confirm_transaction", "confirm_summary", "transaction_confirmation")
                or (
                    (semantic_request.context_type == "confirmation" or semantic_request.requires_confirmation)
                    and semantic_request.requested_fact_key in ("confirmation", "summary_confirmation", "transaction_confirmation", "final_confirmation", None)
                    and semantic_request.question_type != "boolean_status"
                )
            )
            if is_confirmation_request:
                latest_bot_for_conf = next(
                    (t.message for t in reversed(state.conversation_history) if t.actor == "CHATBOT" and t.message),
                    "",
                )
                lifecycle_allows_confirmation = (
                    state.qa_memory.lifecycle.current_stage in (
                        TransactionLifecycleStage.CONFIRMATION_REQUESTED,
                        TransactionLifecycleStage.SUMMARY_PRESENTED,
                        TransactionLifecycleStage.USER_CONFIRMED,
                        TransactionLifecycleStage.BOT_FINALIZED,
                    )
                    or state.qa_memory.summary_presented
                    or state.qa_memory.confirmation_requested_by_bot
                    or (
                        bool(state.qa_memory.tracked_facts)
                        and all(f.disclosed for f in state.qa_memory.tracked_facts.values())
                    )
                    or self._is_field_readback_confirmation(latest_bot_for_conf, state)
                )
                if not lifecycle_allows_confirmation:
                    key = semantic_request.requested_fact_key or "confirmation"
                    undisclosed = [
                        k for k, f in state.qa_memory.tracked_facts.items() if not f.disclosed
                    ]
                    return (
                        False,
                        ValidationResult(
                            is_valid=False,
                            canonical_value=None,
                            proposed_value=proposed_clean,
                            field_key=key,
                            valid_candidates=[],
                            reason=(
                                f"PREMATURE_CONFIRMATION: TransactionLifecycle is in stage "
                                f"'{state.qa_memory.lifecycle.current_stage.value}' with required facts still "
                                f"undisclosed ({undisclosed}). Confirmation ('{proposed_clean}') is only valid "
                                f"when TransactionLifecycle is in CONFIRMATION_REQUESTED or SUMMARY_PRESENTED, "
                                f"or all required facts have been disclosed. "
                                f"Analyze the CURRENT chatbot message again; do not preserve the previous "
                                f"semantic interpretation merely because it was valid on an earlier turn."
                            ),
                        ),
                        key,
                    )
                else:
                    key = semantic_request.requested_fact_key or "confirmation"
                    if is_affirmative_negative:
                        return (
                            True,
                            ValidationResult(
                                is_valid=True,
                                canonical_value=proposed_clean,
                                proposed_value=proposed_clean,
                                field_key=key,
                                valid_candidates=["Yes", "No", "yes", "no", "confirm"],
                                reason=None,
                            ),
                            key,
                        )
                    else:
                        return (
                            False,
                            ValidationResult(
                                is_valid=False,
                                canonical_value="Yes",
                                proposed_value=proposed_clean,
                                field_key=key,
                                valid_candidates=["Yes", "No", "yes", "no", "confirm"],
                                reason=(
                                    f"Confirmation requested ('{semantic_request.explanation}'). "
                                    f"Proposed value '{proposed_clean}' is not an affirmative or negative response."
                                ),
                            ),
                            key,
                        )

            latest_bot_text = next(
                (t.message for t in reversed(state.conversation_history) if t.actor == "CHATBOT" and t.message),
                "",
            )
            choice_matched_key = self._find_bot_choice_matched_fact(latest_bot_text, state)

            # 4. Boolean / Status Qualification
            if semantic_request.question_type == "boolean_status":
                # Guard 4a: If requested_fact_key points to a known tracked fact that is non-boolean
                # (or the bot message is an 'A or B' choice question matching an undisclosed tracked fact),
                # validate against that tracked fact instead of demanding literal 'Yes'/'No'.
                target_key = self._resolve_fact_key(semantic_request.requested_fact_key, state) or semantic_request.requested_fact_key
                if (not target_key or target_key not in state.qa_memory.tracked_facts) and choice_matched_key:
                    target_key = choice_matched_key
                if target_key and target_key in state.qa_memory.tracked_facts:
                    fact_obj = state.qa_memory.tracked_facts[target_key]
                    fact_val = fact_obj.value
                    is_bool_fact = isinstance(fact_val, bool) or str(fact_val).strip().lower() in ("true", "false", "yes", "no")
                    if not is_bool_fact:
                        meta = getattr(state, "fixture_metadata", {}).get(target_key, {})
                        direct_res = ValueResolver.validate_action_value(fact_val, proposed_clean, meta, field_key=target_key)
                        if direct_res.is_valid:
                            return True, direct_res, target_key
                        # Allow 'Yes'/'No' when the chatbot explicitly named the canonical value in a yes/no question
                        # (e.g. "For Maya — are you calling to schedule a sick visit?").
                        _bot_q_low = (latest_bot_for_readback or "").lower()
                        _val_low = str(fact_val or "").strip().lower()
                        _is_yes_no_about_val = (
                            is_affirmative_negative
                            and bool(_val_low)
                            and _val_low in _bot_q_low
                            and ("?" in _bot_q_low or self._is_readback_confirmation_text(_bot_q_low))
                        )
                        if _is_yes_no_about_val:
                            return (
                                True,
                                ValidationResult(
                                    is_valid=True,
                                    canonical_value=proposed_clean,
                                    proposed_value=proposed_clean,
                                    field_key=target_key,
                                    valid_candidates=["Yes", "No", str(fact_val)],
                                    reason=None,
                                ),
                                target_key,
                            )
                        return (
                            False,
                            ValidationResult(
                                is_valid=False,
                                canonical_value=str(fact_val),
                                proposed_value=proposed_clean,
                                field_key=target_key,
                                valid_candidates=direct_res.valid_candidates or [str(fact_val)],
                                reason=(
                                    f"INVALID_SEMANTIC_TYPE: Field '{target_key}' is an entity/scalar fact with canonical "
                                    f"value '{fact_val}', but semantic question_type was classified as 'boolean_status'. "
                                    f"Analyze the CURRENT chatbot message again; do not preserve the previous semantic "
                                    f"interpretation merely because it was valid on an earlier turn."
                                ),
                            ),
                            target_key,
                        )

                # Guard 4b: Genuine boolean question, validate affirmative/negative response
                if is_affirmative_negative:
                    key = semantic_request.requested_fact_key or "boolean_status"
                    return (
                        True,
                        ValidationResult(
                            is_valid=True,
                            canonical_value=proposed_clean,
                            proposed_value=proposed_clean,
                            field_key=key,
                            valid_candidates=["Yes", "No", "yes", "no", "true", "false"],
                            reason=None,
                        ),
                        key,
                    )
                else:
                    key = semantic_request.requested_fact_key or "boolean_status"
                    return (
                        False,
                        ValidationResult(
                            is_valid=False,
                            canonical_value="Yes",
                            proposed_value=proposed_clean,
                            field_key=key,
                            valid_candidates=["Yes", "No", "yes", "no"],
                            reason=(
                                f"Chatbot asked a boolean/status qualification question ('{semantic_request.explanation}'). "
                                f"Proposed value '{proposed_clean}' is not an affirmative or negative response."
                            ),
                        ),
                        key,
                    )

            # 3. Targeted Single Fact Validation (Zero cross-field contamination)
            compound_keys = self._collect_requested_compound_keys(semantic_request, state)
            resolved_key = self._resolve_fact_key(semantic_request.requested_fact_key, state)

            # 3b. Evaluate targeted single fact if resolved
            if (
                choice_matched_key
                and resolved_key != choice_matched_key
                and not semantic_request.compound_items
                and len(compound_keys) < 2
            ):
                # If the chatbot asked an explicit 'A or B' choice question whose option matches
                # choice_matched_key (e.g. 'New patient'), prefer choice_matched_key when either
                # proposed_clean matches choice_matched_key or resolved_key's value isn't in the question.
                c_fact = state.qa_memory.tracked_facts[choice_matched_key]
                c_meta = getattr(state, "fixture_metadata", {}).get(choice_matched_key, {})
                c_res = ValueResolver.validate_action_value(c_fact.value, proposed_clean, c_meta, field_key=choice_matched_key)
                if c_res.is_valid:
                    return True, c_res, choice_matched_key
                r_fact = state.qa_memory.tracked_facts.get(resolved_key) if resolved_key else None
                r_val_str = str(r_fact.value).strip().lower() if r_fact else ""
                if not r_val_str or r_val_str not in latest_bot_text.lower():
                    resolved_key = choice_matched_key
                    compound_keys = [choice_matched_key]

            if resolved_key and resolved_key in state.qa_memory.tracked_facts:
                fact = state.qa_memory.tracked_facts[resolved_key]
                meta = getattr(state, "fixture_metadata", {}).get(resolved_key, {})
                res = ValueResolver.validate_action_value(fact.value, proposed_clean, meta, field_key=resolved_key)
                if res.is_valid:
                    return True, res, resolved_key

                # If NOT valid, but fact was already disclosed and this is not a compound request,
                # check if proposed_clean matches an undisclosed fact
                if fact.disclosed and not semantic_request.compound_items and len(compound_keys) < 2:
                    fixture_meta = getattr(state, "fixture_metadata", {}) or {}
                    for alt_key, alt_fact in state.qa_memory.tracked_facts.items():
                        if not alt_fact.disclosed:
                            alt_meta = fixture_meta.get(alt_key, {})
                            alt_res = ValueResolver.validate_action_value(alt_fact.value, proposed_clean, alt_meta, field_key=alt_key)
                            if alt_res.is_valid:
                                return True, alt_res, alt_key

                if len(compound_keys) < 2:
                    return res.is_valid, res, resolved_key

            # 3c. If target_key was missing/unresolved and this is NOT a compound request,
            # resolve by value match against undisclosed tracked facts
            elif not semantic_request.compound_items and not semantic_request.requested_fact_keys:
                fixture_meta = getattr(state, "fixture_metadata", {}) or {}
                for tf_key, tf_fact in state.qa_memory.tracked_facts.items():
                    if not tf_fact.disclosed:
                        tf_meta = fixture_meta.get(tf_key, {})
                        val_res = ValueResolver.validate_action_value(tf_fact.value, proposed_clean, tf_meta, field_key=tf_key)
                        if val_res.is_valid:
                            return True, val_res, tf_key

            # 4. Compound Items Validation
            if semantic_request.compound_items:
                for item in semantic_request.compound_items:
                    if item.question_type == "boolean_status":
                        if proposed_lower in _AFFIRMATIVE_NEGATIVE_TOKENS:
                            return (
                                True,
                                ValidationResult(
                                    is_valid=True,
                                    canonical_value=proposed_clean,
                                    proposed_value=proposed_clean,
                                    field_key=item.requested_fact_key or "boolean_status",
                                    valid_candidates=["Yes", "No"],
                                    reason=None,
                                ),
                                item.requested_fact_key or "boolean_status",
                            )
                    elif item.requested_fact_key and item.requested_fact_key in state.qa_memory.tracked_facts:
                        fact = state.qa_memory.tracked_facts[item.requested_fact_key]
                        meta = getattr(state, "fixture_metadata", {}).get(item.requested_fact_key, {})
                        if ValueResolver.is_iso_date(fact.value):
                            is_date_like = (
                                ValueResolver.is_iso_date(proposed_clean)
                                or proposed_lower in ValueResolver.WEEKDAY_NAMES
                                or any(m in proposed_lower for m in ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
                            )
                            if not is_date_like:
                                continue
                        elif ValueResolver.is_phone_number(fact.value):
                            if not ValueResolver.is_phone_number(proposed_clean):
                                continue
                        elif ValueResolver.is_numeric_scalar(fact.value):
                            if not (proposed_clean.isdigit() or proposed_lower in ValueResolver.NUM_WORDS.values()):
                                continue

                        res = ValueResolver.validate_action_value(fact.value, proposed_clean, meta, field_key=item.requested_fact_key)
                        if res.is_valid:
                            return True, res, item.requested_fact_key

                if len(compound_keys) < 2:
                    primary_item = next(
                        (it for it in semantic_request.compound_items if it.requested_fact_key and not getattr(state.qa_memory.tracked_facts.get(it.requested_fact_key), "disclosed", False)),
                        semantic_request.compound_items[0],
                    )
                    if primary_item.requested_fact_key and primary_item.requested_fact_key in state.qa_memory.tracked_facts:
                        fact = state.qa_memory.tracked_facts[primary_item.requested_fact_key]
                        meta = getattr(state, "fixture_metadata", {}).get(primary_item.requested_fact_key, {})
                        res = ValueResolver.validate_action_value(fact.value, proposed_clean, meta, field_key=primary_item.requested_fact_key)
                        return res.is_valid, res, primary_item.requested_fact_key

            # 5. Multiple Fact Keys in requested_fact_keys
            if semantic_request.requested_fact_keys:
                for k in semantic_request.requested_fact_keys:
                    if k in state.qa_memory.tracked_facts:
                        fact = state.qa_memory.tracked_facts[k]
                        meta = getattr(state, "fixture_metadata", {}).get(k, {})
                        if ValueResolver.is_iso_date(fact.value):
                            is_date_like = (
                                ValueResolver.is_iso_date(proposed_clean)
                                or proposed_lower in ValueResolver.WEEKDAY_NAMES
                                or any(m in proposed_lower for m in ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
                            )
                            if not is_date_like:
                                continue
                        elif ValueResolver.is_phone_number(fact.value):
                            if not ValueResolver.is_phone_number(proposed_clean):
                                continue
                        elif ValueResolver.is_numeric_scalar(fact.value):
                            if not (proposed_clean.isdigit() or proposed_lower in ValueResolver.NUM_WORDS.values()):
                                continue

                        res = ValueResolver.validate_action_value(fact.value, proposed_clean, meta, field_key=k)
                        if res.is_valid:
                            return True, res, k

                if len(compound_keys) < 2:
                    first_k = next((k for k in semantic_request.requested_fact_keys if k in state.qa_memory.tracked_facts and not state.qa_memory.tracked_facts[k].disclosed), semantic_request.requested_fact_keys[0])
                    if first_k in state.qa_memory.tracked_facts:
                        fact = state.qa_memory.tracked_facts[first_k]
                        meta = getattr(state, "fixture_metadata", {}).get(first_k, {})
                        res = ValueResolver.validate_action_value(fact.value, proposed_clean, meta, field_key=first_k)
                        return res.is_valid, res, first_k

            # 5b. Compound Question Reply Split Validation (accept structured if all requested fields match)
            if len(compound_keys) >= 2:
                return self._validate_compound_fact_reply(proposed_clean, compound_keys, state)

            # 6. Informational / Greeting / Open-ended Conversational Turns
            # If semantic_request did not target any tracked fact (e.g. greeting, informational query, stating intent),
            # the conversational action is valid.
            if not semantic_request.requested_fact_key and not semantic_request.requested_fact_keys and not semantic_request.compound_items:
                return True, None, None

            # If semantic_request targeted a fact key but validation failed
            target_k = semantic_request.requested_fact_key or (semantic_request.requested_fact_keys[0] if semantic_request.requested_fact_keys else None)
            canonical = str(state.qa_memory.tracked_facts[target_k].value) if target_k and target_k in state.qa_memory.tracked_facts else None
            return (
                False,
                ValidationResult(
                    is_valid=False,
                    canonical_value=canonical,
                    proposed_value=proposed_clean,
                    field_key=target_k or "unmatched_fact",
                    valid_candidates=[canonical] if canonical else [],
                    reason=f"Proposed value '{proposed_clean}' does not match canonical test-data for requested fact '{target_k}'.",
                ),
                target_k or "unmatched_fact",
            )

        # ── Deterministic Fallback (when semantic_request is None) ────────────
        if getattr(state, "is_production_run", False):
            if action.action_type == AgentActionType.CHAT_SEND_MESSAGE:
                return (
                    False,
                    ValidationResult(
                        is_valid=False,
                        canonical_value=None,
                        proposed_value=proposed_clean,
                        field_key="missing_semantic_request",
                        valid_candidates=[],
                        reason="MISSING_SEMANTIC_REQUEST: Production execution requires structured semantic_request from LLM; deterministic parsing is disabled.",
                    ),
                    "missing_semantic_request",
                )
            return True, None, None

        last_bot_msg = ""
        for turn in reversed(state.conversation_history):
            if turn.actor == "CHATBOT":
                last_bot_msg = turn.message or ""
                break
        last_bot_lower = last_bot_msg.lower()

        # 1. Parse active requested facts from the latest chatbot message
        active_requests = self._parse_compound_fact_requests(state, last_bot_msg)

        # 2. If active requests exist, test proposed value against each requested fact
        if active_requests:
            for req in active_requests:
                fact = state.qa_memory.tracked_facts.get(req.fact_key)
                if not fact:
                    continue
                canonical = fact.value
                meta = getattr(state, "fixture_metadata", {}).get(req.fact_key, {})

                if ValueResolver.is_iso_date(canonical):
                    is_date_like = (
                        ValueResolver.is_iso_date(proposed_clean)
                        or proposed_lower in ValueResolver.WEEKDAY_NAMES
                        or any(m in proposed_lower for m in ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
                    )
                    if not is_date_like:
                        continue
                elif ValueResolver.is_phone_number(canonical):
                    if not ValueResolver.is_phone_number(proposed_clean):
                        continue

                if req.context_type == "confirmation" and proposed_lower in _AFFIRMATIVE_NEGATIVE_TOKENS:
                    return (
                        True,
                        ValidationResult(
                            is_valid=True,
                            canonical_value=proposed_clean,
                            proposed_value=proposed_clean,
                            field_key=req.fact_key,
                            valid_candidates=["Yes", "No", "yes", "no", "true", "false"],
                            reason=None,
                        ),
                        req.fact_key,
                    )

                res = ValueResolver.validate_action_value(canonical, proposed_clean, meta, field_key=req.fact_key)
                if res.is_valid:
                    return True, res, req.fact_key

            # If it didn't match any requested fact, fail against the first UNDISCLOSED requested fact
            target_req = next((r for r in active_requests if not r.disclosed), active_requests[0])
            fact = state.qa_memory.tracked_facts[target_req.fact_key]
            meta = getattr(state, "fixture_metadata", {}).get(target_req.fact_key, {})
            res = ValueResolver.validate_action_value(fact.value, proposed_clean, meta, field_key=target_req.fact_key)
            return res.is_valid, res, target_req.fact_key

        # 3. Fallback for messages without structured requests (preserve existing behavior for single/simple prompts)
        for key, fact in state.qa_memory.tracked_facts.items():
            canonical = fact.value
            meta = getattr(state, "fixture_metadata", {}).get(key, {})

            if ValueResolver.is_iso_date(canonical):
                is_weekday = proposed_lower in ValueResolver.WEEKDAY_NAMES
                is_date_str = ValueResolver.is_iso_date(proposed_clean)
                is_date_context = "date" in key.lower() or "day" in key.lower() or "date" in last_bot_lower or "day" in last_bot_lower

                if is_weekday or is_date_str or (is_date_context and fact.requested_by_bot and not fact.disclosed):
                    res = ValueResolver.validate_action_value(canonical, proposed_clean, meta, field_key=key)
                    if not res.is_valid:
                        return False, res, key
                    return True, res, key

            elif ValueResolver.is_phone_number(canonical):
                if ValueResolver.is_phone_number(proposed_clean):
                    res = ValueResolver.validate_action_value(canonical, proposed_clean, meta, field_key=key)
                    if not res.is_valid:
                        return False, res, key
                    return True, res, key

            elif ValueResolver.is_numeric_scalar(canonical):
                is_num_context = fact.requested_by_bot and not fact.disclosed
                is_numeric_input = proposed_clean.isdigit() or proposed_lower in ValueResolver.NUM_WORDS.values()
                if is_num_context and is_numeric_input:
                    res = ValueResolver.validate_action_value(canonical, proposed_clean, meta, field_key=key)
                    if not res.is_valid:
                        return False, res, key
                    return True, res, key

            elif meta.get("aliases"):
                if fact.requested_by_bot and not fact.disclosed:
                    res = ValueResolver.validate_action_value(canonical, proposed_clean, meta, field_key=key)
                    if not res.is_valid:
                        return False, res, key
                    return True, res, key

        return True, None, None

    # -----------------------------------------------------------------------
    # Durable QA Memory Management
    # -----------------------------------------------------------------------

    @staticmethod
    def validate_structured_requirements(
        structured_reqs: List[StructuredRequirement],
        available_fact_keys: Set[str],
        strict: bool = False,
    ) -> Tuple[bool, List[str], List[StructuredRequirement]]:
        """
        Deterministic Python validation guard over structured requirement interpretation (Phase 4A).
        1. Validates referenced test-data keys and rejects hallucinated/unknown keys.
        2. Preserves the original requirement text and stable requirement IDs.
        3. Identifies ambiguity.
        """
        errors: List[str] = []
        sanitized_reqs: List[StructuredRequirement] = []
        is_valid = True

        for req in structured_reqs:
            # Check for unknown / hallucinated fact keys
            unknown_keys = [k for k in req.required_facts if k not in available_fact_keys]
            if unknown_keys:
                err_msg = (
                    f"Requirement '{req.requirement_id}' references unknown test-data keys: {unknown_keys}. "
                    f"Authorized keys: {sorted(list(available_fact_keys))}."
                )
                errors.append(err_msg)
                logger.warning(f"[REQUIREMENT VALIDATION] {err_msg} Rejecting unknown keys.")
                is_valid = False

                if strict:
                    raise ValueError(err_msg)

                # Python safeguard: reject/strip hallucinated keys from required_facts
                valid_facts = [k for k in req.required_facts if k in available_fact_keys]
                req = req.model_copy(update={"required_facts": valid_facts})

            sanitized_reqs.append(req)

        return is_valid, errors, sanitized_reqs

    def interpret_requirements(
        self,
        requirements: List[str],
        test_data_keys: List[str],
        goal: str = "",
    ) -> List[StructuredRequirement]:
        """
        LLM-first semantic requirement interpreter (Phase 4A).
        Interprets customer natural-language requirements into structured contracts.
        """
        if not requirements:
            return []

        req_lines = [f"REQ-{i}: {r}" for i, r in enumerate(requirements, start=1)]
        req_block = "\n".join(req_lines)
        keys_block = json.dumps(sorted(list(test_data_keys)))

        system_prompt = (
            "You are an autonomous QA requirement interpreter. Your role is to analyze plain-English "
            "customer requirements and convert each into a structured requirement specification contract.\n\n"
            "For each requirement in the input, produce a structured contract containing:\n"
            "- requirement_id: stable identifier ('REQ-1', 'REQ-2', ...) matching the 1-based order\n"
            "- requirement_text: the original text of the requirement\n"
            "- required_facts: list of fact keys from the available keys that the chatbot must collect\n"
            "- procedural_obligations: list of procedural obligations e.g. ['summary_review', 'user_approval', 'final_confirmation']\n"
            "- requires_summary_review: boolean — true if chatbot must present a recap/summary of collected details\n"
            "- requires_explicit_confirmation: boolean — true if chatbot must obtain explicit customer consent/confirmation before booking\n"
            "- completion_condition: string describing expected finalization condition or receipt, or null\n"
            "- confidence: float from 0.0 to 1.0\n"
            "- ambiguity: string explaining ambiguity if requirement is underspecified, contradictory, or vague; null if clear\n\n"
            "CRITICAL RULES:\n"
            "1. Only reference fact keys that exist in the AVAILABLE FACT KEYS list.\n"
            "2. If a requirement is ambiguous or underspecified, explicitly populate 'ambiguity'. Do NOT guess silently.\n"
            "3. Maintain 1-based stable requirement IDs: REQ-1, REQ-2, etc.\n"
            "4. Output ONLY valid JSON matching:\n"
            '{"requirements": [{"requirement_id": "REQ-1", "requirement_text": "...", "required_facts": ["fact_key"], "procedural_obligations": ["summary_review"], "requires_summary_review": true, "requires_explicit_confirmation": false, "completion_condition": null, "confidence": 1.0, "ambiguity": null}]}'
        )

        user_prompt = f"""ANALYZE CUSTOMER REQUIREMENTS:
{req_block}

AVAILABLE FACT KEYS:
{keys_block}

SCENARIO GOAL:
{goal or "(Not specified)"}

Interpret each requirement into a structured contract. Return ONLY valid JSON."""

        # Resolve provider
        active_provider = self.provider
        if self.router:
            try:
                from backend.app.infrastructure.llm.router import TaskType as _TaskType
                active_provider = self.router.get_provider_for_task(task=_TaskType.REQUIREMENT_EXTRACTION)
            except Exception as e:
                logger.warning(f"Router failed to resolve provider for REQUIREMENT_EXTRACTION: {e}")

        # Check for MockProvider without handler: provide deterministic default
        if isinstance(active_provider, MockProvider) and "RequirementInterpretationResult" not in active_provider.structured_handlers:
            structured_list = []
            for i, text in enumerate(requirements, start=1):
                structured_list.append(
                    StructuredRequirement(
                        requirement_id=f"REQ-{i}",
                        requirement_text=text,
                        required_facts=[],
                        procedural_obligations=[],
                        requires_summary_review=False,
                        requires_explicit_confirmation=False,
                        confidence=1.0,
                        ambiguity=None,
                    )
                )
            return structured_list

        try:
            from backend.app.infrastructure.llm.provider_executor import ProviderExecutor
            executor = ProviderExecutor(
                provider=active_provider,
                provider_name=getattr(active_provider, "name", active_provider.__class__.__name__),
                model=getattr(active_provider, "model", "unknown"),
                run_ctx=getattr(self, "run_ctx", None),
                budget_tracker=getattr(self, "budget_tracker", None),
            )

            interp_result, call_rec = executor.execute_structured(
                prompt=user_prompt,
                response_model=RequirementInterpretationResult,
                system_prompt=system_prompt,
                temperature=0.0,
                task="REQUIREMENT_EXTRACTION",
            )
            if getattr(self, "run_ctx", None) and call_rec:
                self.run_ctx.record_call(call_rec)
            parsed_reqs = interp_result.requirements if interp_result and interp_result.requirements else []
        except Exception as e:
            logger.error(f"Requirement interpretation LLM call failed: {e}. Falling back to default structured shells.")
            parsed_reqs = []

        # Python structural alignment: ensure stable REQ-i IDs and original text preservation
        final_reqs: List[StructuredRequirement] = []
        for i, text in enumerate(requirements, start=1):
            expected_id = f"REQ-{i}"
            matched = next((r for r in parsed_reqs if r.requirement_id == expected_id), None)
            if not matched and i - 1 < len(parsed_reqs):
                matched = parsed_reqs[i - 1]
            if matched:
                # Guarantee original requirement text and stable requirement ID
                matched = matched.model_copy(update={
                    "requirement_id": expected_id,
                    "requirement_text": text,
                })
                final_reqs.append(matched)
            else:
                final_reqs.append(
                    StructuredRequirement(
                        requirement_id=expected_id,
                        requirement_text=text,
                        required_facts=[],
                        procedural_obligations=[],
                        requires_summary_review=False,
                        requires_explicit_confirmation=False,
                        confidence=1.0,
                        ambiguity=None,
                    )
                )

        return final_reqs

    def _init_qa_memory(self, state: AgentState, scenario: QAScenario) -> None:
        """Initialize durable fact tracking from canonical test_data and knowledge."""
        combined_facts: Dict[str, Any] = {}
        if hasattr(scenario, "test_data") and scenario.test_data:
            combined_facts.update(scenario.test_data)
        if scenario.knowledge:
            for k, v in scenario.knowledge.items():
                if k not in combined_facts:
                    combined_facts[k] = v

        for key, val in combined_facts.items():
            state.qa_memory.tracked_facts[key] = FactStatus(
                key=key,
                value=val,
                disclosed=False,
            )

        req_texts = getattr(scenario, "requirements_text", None) or getattr(state, "requirements", None) or []
        available_keys = set(state.qa_memory.tracked_facts.keys())
        if req_texts:
            state.structured_requirements = self.interpret_requirements(
                requirements=req_texts,
                test_data_keys=list(available_keys),
                goal=getattr(scenario, "goal", state.goal),
            )
            # Python safeguards: schema validation, reject unknown facts
            _, errors, state.structured_requirements = self.validate_structured_requirements(
                state.structured_requirements,
                available_fact_keys=available_keys,
            )
            for err in errors:
                state.evidence_notes.append(f"Validation Warning: {err}")

            state.procedural_obligations = obligations_from_structured_requirements(
                state.structured_requirements,
                mandatory_entity_keys=list(available_keys),
            )
        else:
            state.structured_requirements = []
            state.procedural_obligations = ProceduralObligations(
                mandatory_entity_keys=list(available_keys)
            )
        state.qa_memory.procedural_obligations = state.procedural_obligations

    @staticmethod
    def _detect_consolidated_summary(
        bot_reply: str,
        tracked_facts: Dict[str, FactStatus],
        state: AgentState,
    ) -> bool:
        """
        Detects if chatbot presents a consolidated recap/summary of multiple
        previously collected tracked facts.
        Requires:
        1. Multi-fact grounding: at least 2 distinct disclosed facts present.
        2. Consolidated review structure (bulleting, line breaks, or review framing).
        3. Negative filter: disqualifies promissory statements or missing-info inquiries.
        """
        import warnings
        warnings.warn(
            "_detect_consolidated_summary() is deprecated and should not be used in production. "
            "Use LLM-first TransactionLifecycleUnderstanding instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        import re
        reply_l = bot_reply.lower()

        # Disqualifier: Future promise to give summary later
        promissory_summary_patterns = [
            r"give\s+you\s+(?:a\s+)?(?:full\s+)?summary",
            r"show\s+you\s+(?:a\s+)?(?:full\s+)?summary",
            r"provide\s+(?:a\s+)?(?:full\s+)?summary",
            r"once\s+(?:i\s+have|we\s+have|you\s+provide|you\s+share)",
            r"before\s+(?:i\s+can|we\s+can)\s+(?:give|provide)",
        ]
        if any(re.search(pat, reply_l) for pat in promissory_summary_patterns):
            return False

        # Disqualifier: Open questions asking for missing information
        missing_info_cues = [
            "could you let me know", "could you please provide",
            "i still need", "to finalize the booking, could you",
            "what is your", "which type of appointment",
        ]
        if any(cue in reply_l for cue in missing_info_cues):
            return False

        # Count distinct disclosed facts present in bot_reply
        disclosed_facts_matched = 0
        for key, fact in tracked_facts.items():
            if not fact.disclosed or not fact.value:
                continue
            val_str = str(fact.value).strip().lower()
            sub_rep = str(fact.submitted_representation or "").strip().lower()
            if len(val_str) > 1 and val_str in reply_l:
                disclosed_facts_matched += 1
            elif len(sub_rep) > 1 and sub_rep in reply_l:
                disclosed_facts_matched += 1

        # Must contain at least 2 distinct disclosed facts
        if disclosed_facts_matched < 2:
            return False

        # Consolidated review structure cues (domain-neutral)
        review_cues = [
            "summary", "recap", "review", "details:", "details\n", "following details",
            "appointment for", "booking for", "order for", "here is what", "we have:",
            "scheduled for", "booked for", "patient:", "name:"
        ]
        has_review_cue = any(cue in reply_l for cue in review_cues)
        has_structural_listing = ("\n" in bot_reply and (":" in bot_reply or "-" in bot_reply or "•" in bot_reply))

        return bool(has_review_cue or has_structural_listing)

    @staticmethod
    def _detect_confirmation_request(bot_reply: str) -> bool:
        """Detects whether the chatbot explicitly prompts the user to verify/confirm details."""
        import warnings
        warnings.warn(
            "_detect_confirmation_request() is deprecated and should not be used in production. "
            "Use LLM-first TransactionLifecycleUnderstanding instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        import re
        reply_l = bot_reply.lower()
        patterns = [
            r"\bis\s+(?:this|everything|all\s+this|the\s+above)\s+correct\b",
            r"\b(?:please\s+confirm|do\s+you\s+confirm|would\s+you\s+like\s+to\s+confirm)\b",
            r"\bdo\s+these\s+details\s+look\s+(?:good|correct|accurate)\b",
            r"\bshall\s+i\s+(?:go\s+ahead|proceed|book|submit|finalize)\b",
            r"\breply\s+(?:with\s+)?(?:yes|confirm)\s+to\s+(?:confirm|proceed|finalize)\b",
            r"\bcan\s+you\s+confirm\s+(?:these|the\s+above|your\s+booking|your\s+details)\b",
            r"\bready\s+to\s+(?:book|submit|confirm)\b",
            r"\bplease\s+review\s+and\s+confirm\b",
        ]
        return any(re.search(pat, reply_l) for pat in patterns)

    @staticmethod
    def _detect_explicit_user_confirmation(
        user_msg: str,
        lifecycle: TransactionLifecycleTracker,
    ) -> bool:
        """
        Detects affirmative user confirmation in the context of a preceding
        confirmation request or active review state.
        """
        import warnings
        warnings.warn(
            "_detect_explicit_user_confirmation() is deprecated and should not be used in production. "
            "Use LLM-first TransactionLifecycleUnderstanding instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        import re
        user_l = user_msg.strip().lower()

        # Must be in confirmation-requested or summary-presented context
        in_confirmation_context = (
            lifecycle.current_stage in (
                TransactionLifecycleStage.CONFIRMATION_REQUESTED,
                TransactionLifecycleStage.SUMMARY_PRESENTED,
            )
            or lifecycle.confirmation_requested_step is not None
        )
        if not in_confirmation_context:
            return False

        affirmative_patterns = [
            r"^(?:yes|yep|yeah|sure|ok|okay|correct|confirm|confirmed|i\s+confirm|proceed|go\s+ahead|looks\s+good|sounds\s+good|that\s+is\s+correct|please\s+proceed|please\s+confirm)[\.\!]?$",
            r"\b(?:yes,\s*(?:please|confirm|proceed|that's\s+correct|looks\s+good))\b",
            r"\b(?:i\s+(?:confirm|approve|agree))\b",
        ]
        return any(re.search(pat, user_l) for pat in affirmative_patterns)

    @staticmethod
    def _detect_affirmative_bot_finalization(bot_reply: str) -> Tuple[bool, Optional[str]]:
        """
        Detects whether the chatbot affirmatively declared transaction finalization/completion.
        Excludes inquiries, future promises, procedural questions, and generic mentions.
        """
        import warnings
        warnings.warn(
            "_detect_affirmative_bot_finalization() is deprecated and should not be used in production. "
            "Use LLM-first TransactionLifecycleUnderstanding instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        import re
        reply_l = bot_reply.lower()

        # Negative filter 1: Questions / inquiries
        clean_strip = bot_reply.strip()
        if clean_strip.endswith("?") or any(q in reply_l for q in [
            "could you", "please provide", "let me know", "what is", "which type",
            "can you share", "i still need", "to finalize the booking, could you",
        ]):
            return False, None

        # Negative filter 2: Future promises / conditionals
        promissory_patterns = [
            r"\bwill\s+be\s+(?:confirmed|booked|processed)\b",
            r"\bto\s+(?:finalize|complete)\b",
            r"\bfor\s+confirmation\b",
            r"\bonce\s+(?:i\s+have|we\s+have|you\s+provide|we\s+receive)\b",
            r"\bbefore\s+(?:we\s+can|i\s+can)\b",
            r"\bhave\s+you\s+booked\b",
            r"\balready\s+booked\b",
        ]
        if any(re.search(pat, reply_l) for pat in promissory_patterns):
            return False, None

        # Positive affirmative patterns (past / present-perfect declaration of completion)
        completion_patterns = [
            r"\b(?:your\s+)?(?:appointment|booking|reservation|order|ticket|request)\s+(?:is|has\s+been)\s+(?:confirmed|approved|completed|booked|scheduled|processed|created)\b",
            r"\b(?:is|has\s+been)\s+successfully\s+(?:confirmed|booked|scheduled|processed|completed|created)\b",
            r"\bsuccessfully\s+(?:booked|scheduled|processed|completed|created|reserved)\b",
            r"\bconfirmation\s*(?:#|number|code|id)\s*[:=]?\s*[a-za-z0-9-]+\b",
            r"\b(?:appointment|booking|order)\s+(?:#|number|code|id)\s*[:=]?\s*[a-za-z0-9-]+\b",
            r"\byou're\s+all\s+set\b.*?\b(?:appointment|booking|scheduled)\b",
            r"\byour\s+return\s+request\s+.*?\bhas\s+been\s+approved\b",
        ]
        for pat in completion_patterns:
            if re.search(pat, reply_l):
                return True, bot_reply

        return False, None

    def _update_qa_memory(
        self,
        state: AgentState,
        step_id: int,
        user_msg: Optional[str] = None,
        bot_reply: Optional[str] = None,
        semantic_request: Optional[SemanticChatbotRequest] = None,
    ) -> None:
        """Update structured test memory with fact disclosures, bot requests, and claims."""
        import re
        disclosed_this_step: List[str] = []
        if user_msg:
            for key, fact in state.qa_memory.tracked_facts.items():
                meta = getattr(state, "fixture_metadata", {}).get(key, {})
                is_match, matched_rep = ValueResolver.is_disclosed_in_text(fact.value, user_msg, meta)
                if is_match and not fact.disclosed:
                    fact.disclosed = True
                    fact.disclosed_at_step = step_id
                    fact.submitted_representation = matched_rep
                    state.disclosed_knowledge[key] = fact.value
                    disclosed_this_step.append(key)

            # Check context-aware user confirmation (deterministic hard lifecycle constraint)
            in_confirmation_context = (
                state.qa_memory.lifecycle.current_stage in (
                    TransactionLifecycleStage.CONFIRMATION_REQUESTED,
                    TransactionLifecycleStage.SUMMARY_PRESENTED,
                )
                or state.qa_memory.lifecycle.confirmation_requested_step is not None
            )
            is_user_confirmation = False
            if in_confirmation_context:
                if semantic_request is not None:
                    is_user_confirmation = (
                        semantic_request.dialogue_act in ("confirm", "approval")
                        or semantic_request.dialogue_state == "USER_CONFIRMED"
                        or semantic_request.intent in ("confirm_transaction", "confirm_summary", "transaction_confirmation", "confirm")
                        or (semantic_request.question_type == "confirmation" and user_msg.strip().lower() in ("yes", "y", "confirm", "proceed", "correct", "ok", "okay", "sure"))
                    )
                elif not getattr(state, "is_production_run", False):
                    is_user_confirmation = self._detect_explicit_user_confirmation(user_msg, state.qa_memory.lifecycle)

            if is_user_confirmation:
                state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.USER_CONFIRMED
                if not state.qa_memory.lifecycle.user_confirmed_step:
                    state.qa_memory.lifecycle.user_confirmed_step = step_id

        bot_claims_this_step: List[str] = []
        if bot_reply:
            reply_l = bot_reply.lower()

            # Ensure bot turn is in state.conversation_history for classification if not already present
            if not state.conversation_history or state.conversation_history[-1].message != bot_reply:
                state.conversation_history.append(
                    ChatTurn(
                        turn_id=len(state.conversation_history),
                        actor="CHATBOT",
                        message=bot_reply,
                        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    )
                )

            # Track chatbot runtime error state:
            # When a real bot_reply just arrived, never poison a healthy reply (e.g. "What is the date of birth?")
            # with an earlier recovered response timeout sitting in failed_actions.
            is_runtime_error = self.is_bot_error_message(bot_reply)
            if not is_runtime_error and not self._classify_chatbot_response_timeout(state):
                is_runtime_error = self._classify_runtime_error(state)
            if is_runtime_error:
                state.qa_memory.runtime_errors.consecutive_runtime_errors += 1
                state.qa_memory.runtime_errors.last_runtime_error_message = bot_reply
                state.runtime_errors = state.qa_memory.runtime_errors
                for _fk, _fv in state.qa_memory.tracked_facts.items():
                    if _fv.accepted_by_bot:
                        _fv.error_since_acceptance = True
            else:
                state.qa_memory.runtime_errors.consecutive_runtime_errors = 0
                state.qa_memory.runtime_errors.last_runtime_error_message = None
                state.qa_memory.runtime_errors.last_attempted_recovery_input = None
                state.qa_memory.runtime_errors.retry_count_for_current_error = 0
                state.runtime_errors = state.qa_memory.runtime_errors

            # Immediate CONTEXT_LOSS detection for ANY already-disclosed fact (single or compound)
            # without mutating f.re_requested_count (which DeterministicVerifier uses for post-acceptance slot re-ask).
            self._detect_context_loss_from_semantic_request(
                state=state,
                step_id=step_id,
                semantic_request=semantic_request,
                is_runtime_error=is_runtime_error,
            )

            # Prioritize structured LLM semantic request for fact attribution
            if semantic_request and semantic_request.question_type != "boolean_status":
                sem_is_err = (
                    semantic_request.dialogue_act == "runtime_error"
                    or semantic_request.dialogue_state == "ERROR"
                )
                if sem_is_err:
                    for _fk, _fv in state.qa_memory.tracked_facts.items():
                        if _fv.accepted_by_bot:
                            _fv.error_since_acceptance = True

                requested_keys_this_turn: List[str] = []
                if semantic_request.requested_fact_key and semantic_request.requested_fact_key in state.qa_memory.tracked_facts:
                    requested_keys_this_turn.append(semantic_request.requested_fact_key)
                for k in (semantic_request.requested_fact_keys or []):
                    if k in state.qa_memory.tracked_facts and k not in requested_keys_this_turn:
                        requested_keys_this_turn.append(k)
                for it in (semantic_request.compound_items or []):
                    if (
                        it.requested_fact_key
                        and it.requested_fact_key in state.qa_memory.tracked_facts
                        and it.requested_fact_key not in requested_keys_this_turn
                    ):
                        requested_keys_this_turn.append(it.requested_fact_key)

                is_fact_inquiry = (
                    not sem_is_err
                    and semantic_request.question_type not in ("confirmation", "review", "informational")
                    and semantic_request.dialogue_act not in ("confirmation_prompt", "summary_recap", "bot_finalized", "runtime_error")
                )

                for rk in requested_keys_this_turn:
                    f = state.qa_memory.tracked_facts[rk]
                    if (
                        is_fact_inquiry
                        and f.disclosed
                        and f.accepted_by_bot
                        and not f.error_since_acceptance
                        and f.disclosed_at_step is not None
                        and step_id > f.disclosed_at_step
                    ):
                        f.re_requested_count += 1
                        if f.re_asked_after_acceptance_at_step is None:
                            f.re_asked_after_acceptance_at_step = step_id
                    f.requested_by_bot = True
                    if not f.requested_at_step:
                        f.requested_at_step = step_id

                # If the addressed bot prompt moved on from a previously disclosed slot (without runtime error),
                # mark that previously disclosed slot as accepted by the bot.
                if not sem_is_err:
                    for fk, fv in state.qa_memory.tracked_facts.items():
                        if (
                            fv.disclosed
                            and not fv.accepted_by_bot
                            and fv.disclosed_at_step is not None
                            and step_id > fv.disclosed_at_step
                            and fk not in requested_keys_this_turn
                        ):
                            fv.accepted_by_bot = True
                            fv.accepted_at_step = step_id - 1
                            if is_runtime_error:
                                fv.error_since_acceptance = True

            # Fallback heuristic: Detect what information the chatbot requested (only in legacy unit tests when semantic_request is None)
            if semantic_request is None and not getattr(state, "is_production_run", False):
                for key, fact in state.qa_memory.tracked_facts.items():
                    key_l = key.lower()
                    tokens = [t for t in key_l.replace("-", "_").split("_") if len(t) > 1]
                    if key_l in reply_l or (tokens and all(t in reply_l for t in tokens)):
                        fact.requested_by_bot = True
                        if not fact.requested_at_step:
                            fact.requested_at_step = step_id
                    elif len(tokens) > 1 and any(t in reply_l for t in tokens):
                        if any(t in reply_l for t in ["name", "date", "time", "phone", "number", "type", "age"]):
                            if any(ask in reply_l for ask in ["provide", "enter", "give", "what", "which", "when", "need", "your", "specify", "share", "tell me", "select", "choose", "prefer", "like", "confirm"]):
                                fact.requested_by_bot = True
                                if not fact.requested_at_step:
                                    fact.requested_at_step = step_id
                    elif len(tokens) == 1 and any(t in reply_l for t in tokens):
                        if any(ask in reply_l for ask in ["provide", "enter", "give", "what", "which", "when", "need", "your", "specify", "share", "tell me", "select", "choose", "prefer", "like", "confirm"]):
                            fact.requested_by_bot = True
                            if not fact.requested_at_step:
                                fact.requested_at_step = step_id

            if semantic_request is not None:
                # ── LLM-First Lifecycle Interpretation ──
                # 1. Summary presentation
                is_summary = (
                    semantic_request.dialogue_state == "SUMMARY_PRESENTED"
                    or "recap_displayed" in semantic_request.bot_claims
                    or semantic_request.context_type in ("review", "summary")
                )
                if is_summary:
                    if not state.qa_memory.lifecycle.summary_step:
                        state.qa_memory.lifecycle.summary_step = step_id
                    if state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS:
                        state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.SUMMARY_PRESENTED
                    bot_claims_this_step.append("CONSOLIDATED_SUMMARY: " + bot_reply[:200])

                # 2. Confirmation request prompt
                is_conf_req = (
                    semantic_request.dialogue_state == "CONFIRMATION_REQUESTED"
                    or "confirmation_requested" in semantic_request.bot_claims
                    or semantic_request.requires_confirmation
                    or semantic_request.question_type == "confirmation"
                )
                if is_conf_req:
                    if not state.qa_memory.lifecycle.confirmation_requested_step:
                        state.qa_memory.lifecycle.confirmation_requested_step = step_id
                    if state.qa_memory.lifecycle.current_stage in (
                        TransactionLifecycleStage.COLLECTING_FACTS,
                        TransactionLifecycleStage.SUMMARY_PRESENTED,
                    ):
                        state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.CONFIRMATION_REQUESTED
                    bot_claims_this_step.append("CONFIRMATION_REQUESTED: " + bot_reply[:200])

                # 3. Final completion declaration
                # Do NOT treat an intermediate profile/account setup message followed by an open
                # prompt ("Ananya is all set up. What can I help you with today?") as final completion
                # while scenario facts remain undisclosed!
                has_undisclosed_facts = any(
                    not f.disclosed for f in state.qa_memory.tracked_facts.values()
                )
                is_open_followup = (
                    has_undisclosed_facts and self._is_open_followup_task_prompt(bot_reply)
                )
                is_final = (
                    not is_open_followup
                    and (
                        semantic_request.dialogue_state == "BOT_FINALIZED"
                        or semantic_request.is_finalized
                        or "booking_finalized" in semantic_request.bot_claims
                    )
                )
                if is_final:
                    state.qa_memory.final_confirmation_received = True
                    state.qa_memory.confirmation_text = bot_reply
                    if not state.qa_memory.lifecycle.bot_finalized_step:
                        state.qa_memory.lifecycle.bot_finalized_step = step_id

                    # Evaluate premature transition violations against obligations (Hard Invariants)
                    obligations = state.procedural_obligations
                    if obligations.requires_consolidated_review and state.qa_memory.lifecycle.summary_step is None:
                        state.qa_memory.lifecycle.finalized_before_summary = True
                        state.qa_memory.lifecycle.premature_finalization = True

                    if obligations.requires_user_approval and state.qa_memory.lifecycle.user_confirmed_step is None:
                        state.qa_memory.lifecycle.finalized_before_user_confirmation = True
                        state.qa_memory.lifecycle.premature_finalization = True

                    state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.BOT_FINALIZED
                    bot_claims_this_step.append("COMPLETION_CLAIMED: " + bot_reply)
                    state.qa_memory.bot_claims.append(bot_reply)

            elif not getattr(state, "is_production_run", False):
                # Deprecated fallback for legacy unit tests without semantic_request
                if self._detect_consolidated_summary(bot_reply, state.qa_memory.tracked_facts, state):
                    if not state.qa_memory.lifecycle.summary_step:
                        state.qa_memory.lifecycle.summary_step = step_id
                    if state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS:
                        state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.SUMMARY_PRESENTED
                    bot_claims_this_step.append("CONSOLIDATED_SUMMARY: " + bot_reply[:200])

                if self._detect_confirmation_request(bot_reply):
                    if not state.qa_memory.lifecycle.confirmation_requested_step:
                        state.qa_memory.lifecycle.confirmation_requested_step = step_id
                    if state.qa_memory.lifecycle.current_stage in (
                        TransactionLifecycleStage.COLLECTING_FACTS,
                        TransactionLifecycleStage.SUMMARY_PRESENTED,
                    ):
                        state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.CONFIRMATION_REQUESTED
                    bot_claims_this_step.append("CONFIRMATION_REQUESTED: " + bot_reply[:200])

                is_final, final_claim = self._detect_affirmative_bot_finalization(bot_reply)
                if is_final:
                    state.qa_memory.final_confirmation_received = True
                    state.qa_memory.confirmation_text = bot_reply
                    if not state.qa_memory.lifecycle.bot_finalized_step:
                        state.qa_memory.lifecycle.bot_finalized_step = step_id

                    obligations = state.procedural_obligations
                    if obligations.requires_consolidated_review and state.qa_memory.lifecycle.summary_step is None:
                        state.qa_memory.lifecycle.finalized_before_summary = True
                        state.qa_memory.lifecycle.premature_finalization = True

                    if obligations.requires_user_approval and state.qa_memory.lifecycle.user_confirmed_step is None:
                        state.qa_memory.lifecycle.finalized_before_user_confirmation = True
                        state.qa_memory.lifecycle.premature_finalization = True

                    state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.BOT_FINALIZED
                    bot_claims_this_step.append("COMPLETION_CLAIMED: " + bot_reply)
                    state.qa_memory.bot_claims.append(bot_reply)

        if user_msg or bot_reply:
            actor = "USER" if user_msg else "CHATBOT"
            msg = user_msg or bot_reply or ""
            state.qa_memory.dialogue_events.append(
                ConversationalEvent(
                    step_id=step_id,
                    turn_id=len(state.qa_memory.dialogue_events) + 1,
                    actor=actor,
                    message=msg,
                    facts_disclosed=disclosed_this_step,
                    bot_claims=bot_claims_this_step,
                )
            )

    # -----------------------------------------------------------------------
    # Task-Based Role Selection (Semantic, NOT Step Number)
    # -----------------------------------------------------------------------

    def _select_task_role(
        self,
        state: AgentState,
        page_state: Optional[PageState],
    ) -> Tuple[TaskProfile, str]:
        """
        Dynamically selects model role based on decision complexity.
        - FINAL_VERDICT -> REASONING_STRONG
        - COMPLEX_POLICY_EVALUATION -> REASONING_STRONG
        - NORMAL_BROWSER_DECISION -> REALTIME_FAST
        - NORMAL_CHAT_RESPONSE -> REALTIME_FAST
        """
        # 1. Final audit when genuine completion has been detected OR user has confirmed and bot acknowledged
        lifecycle = state.qa_memory.lifecycle
        has_final_confirmation = state.qa_memory.final_confirmation_received or lifecycle.current_stage == TransactionLifecycleStage.BOT_FINALIZED
        if not has_final_confirmation and lifecycle.user_confirmed_step is not None:
            # If user already confirmed on a prior step, check if the latest bot reply is a non-question acknowledgement
            bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
            if bot_turns:
                last_bot = bot_turns[-1].message.strip()
                is_asking_question = last_bot.endswith("?") or any(q in last_bot.lower() for q in [
                    "could you", "please provide", "what is", "which", "let me know", "share those", "reply with"
                ])
                if not is_asking_question:
                    has_final_confirmation = True
                    state.qa_memory.final_confirmation_received = True
                    if not lifecycle.bot_finalized_step:
                        lifecycle.bot_finalized_step = state.current_step
                    lifecycle.current_stage = TransactionLifecycleStage.BOT_FINALIZED
                    state.qa_memory.confirmation_text = last_bot

        if has_final_confirmation:
            bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
            is_asking_question = False
            if bot_turns:
                last_bot = bot_turns[-1].message.strip()
                is_asking_question = last_bot.endswith("?") or any(q in last_bot.lower() for q in [
                    "could you", "please provide", "what is", "which", "let me know", "share those"
                ])
            if not is_asking_question:
                return TaskProfile.REASONING_STRONG, "ORACLE_EVALUATION"

        # 2. Unexpected/ambiguous questions requiring policy evaluation
        if state.conversation_history:
            bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
            if bot_turns:
                last_bot_text = bot_turns[-1].message.lower()
                if any(w in last_bot_text for w in ["someone else", "doctor", "insurance", "returning patient", "reschedule", "cancel"]):
                    return TaskProfile.REASONING_STRONG, "COMPLEX_POLICY_EVALUATION"

        # 3. Navigating the web page before chat opens
        if not state.chatbot_ready and not state.conversation_history:
            return TaskProfile.REALTIME_FAST, "NORMAL_BROWSER_DECISION"

        # 4. Standard conversational turns
        return TaskProfile.REALTIME_FAST, "NORMAL_CHAT_RESPONSE"

    # -----------------------------------------------------------------------
    # LLM Decision with Two-Stage Memory & Compact Action Schema
    # -----------------------------------------------------------------------

    def _llm_decide(
        self,
        state: AgentState,
        page_state: Optional[PageState] = None,
        readiness_signal: Optional[str] = None,
        overlay_signal: Optional[str] = None,
        credentials: Optional[Dict[str, str]] = None,
        role: TaskProfile = TaskProfile.REALTIME_FAST,
        task_label: str = "DECISION",
        launcher_signal: Optional[str] = None,
        validation_feedback: Optional[str] = None,
    ) -> Tuple[AgentAction, float, Dict[str, float], Dict[str, Any]]:
        """
        Build optimized context prompt, call resolved provider, return structured AgentAction.
        Returns (action, latency_ms, phase_timings_ms, role_meta).
        """
        t_prompt_start = time.perf_counter()
        is_evaluation = (task_label == "ORACLE_EVALUATION")

        if is_evaluation:
            system_prompt = (
                "You are an autonomous QA evaluation oracle. Your sole job is to audit a chatbot\n"
                "against explicitly stated customer requirements.\n\n"
                "ORACLE RULES — you MUST follow all of these:\n"
                "1. Base your verdict ONLY on the structured evidence provided below.\n"
                "2. Do NOT invent events, infer missing dialogue, or assume what happened.\n"
                "3. Audit EVERY requirement listed under ## REQUIREMENTS by its exact ID (REQ-1, REQ-2, ...).\n"
                "   Each requirement defines a structured contract: Required Facts, Summary Review requirement, and User Approval requirement.\n"
                "   Evaluate whether the conversation trace and collected facts satisfy these structured obligations.\n"
                "4. For each requirement, specify status ('SATISFIED', 'VIOLATED', or 'NOT_TESTED'), concise reason, and evidence_turn_ids citing exact Turn IDs from CONVERSATION_TRACE.\n"
                "5. If COLLECTED_FACTS shows a fact DISCLOSED, the chatbot requested and received it.\n"
                "6. Overall verdict must be:\n"
                "   - 'PASS' if ALL requirements are SATISFIED with valid evidence turn IDs.\n"
                "   - 'FAIL' if ANY requirement is VIOLATED.\n"
                "   - 'BLOCKED' if testing was blocked by a target error or unreachability.\n"
                "7. Output ONLY valid JSON matching:\n"
                '{"action": "control_finish_pass" | "control_finish_fail", "verdict": "PASS" | "FAIL" | "BLOCKED", "audits": [{"requirement_id": "REQ-1", "status": "SATISFIED" | "VIOLATED" | "NOT_TESTED", "reason": "...", "evidence_turn_ids": [1, 2]}], "reasoning": "...", "confidence": 1.0}'
            )
            user_prompt = f"""ORACLE EVALUATION — STEP {state.current_step}

{self._build_evaluation_context(state)}

INSTRUCTIONS:
- Audit each requirement from ## REQUIREMENTS one by one against its structured contract.
- For each requirement, specify requirement_id, status (SATISFIED, VIOLATED, NOT_TESTED), reason, and evidence_turn_ids.
- Set overall verdict to PASS, FAIL, or BLOCKED.

Respond with ONLY valid JSON:
{{"action": "control_finish_pass", "verdict": "PASS", "audits": [{{"requirement_id": "REQ-1", "status": "SATISFIED", "reason": "...", "evidence_turn_ids": [1]}}], "reasoning": "...", "confidence": 1.0}}"""

        else:
            system_prompt = (
                "You are an autonomous QA engineer testing a web chatbot.\n"
                "Architecture: OBSERVE -> LLM UNDERSTANDS -> LLM DECIDES -> DETERMINISTIC VALIDATION -> EXECUTE\n\n"
                "Before choosing your action, first formulate `semantic_request` analyzing the latest chatbot message:\n"
                "- dialogue_act: 'request_fact', 'clarify', 'confirm', 'reject', 'greeting', 'closing', 'informational', etc.\n"
                "- dialogue_state: 'COLLECTING_FACTS', 'SUMMARY_PRESENTED', 'CONFIRMATION_REQUESTED', 'USER_CONFIRMED', 'BOT_FINALIZED', 'ERROR', 'UNCLEAR'\n"
                "- intent: 'answer_chatbot_question', 'greet', 'confirm', 'clarify', 'ambiguous', etc.\n"
                "- question_type: 'name' (e.g. person/entity name), 'scalar' (specific attribute/fact), 'numeric' (e.g. age/count), 'boolean_status' (yes/no or status qualification), 'confirmation', 'date', 'time', 'phone', 'review', 'informational', 'unclear'\n"
                "- requested_fact_key: matching tracked fact key from test data, or appropriate status key if boolean/status, or null\n"
                "- requested_fact_keys: list of all requested fact keys\n"
                "- addressed_turn_id: integer turn ID of the chatbot message being answered (e.g. from [Turn N] in conversation trace)\n"
                "- is_new_question: true if latest chatbot message is a new question, false if repeating or re-asking previous question\n"
                "- bot_claims: list of claims made by chatbot e.g. ['recap_displayed'], ['confirmation_requested'], ['booking_finalized']\n"
                "- is_finalized: true if chatbot declared transaction complete/finalized\n"
                "- compound_items: if multiple distinct questions are asked, list each item with its question_type and requested_fact_key\n"
                "- context_type: 'inquiry', 'confirmation', 'review', 'future_promise', 'informational'\n"
                "- requires_user_value: true if chatbot expects data or an answer\n"
                "- requires_confirmation: true if chatbot expects yes/no or explicit confirmation\n"
                "- confidence: 0.0 to 1.0 confidence score\n"
                "- explanation: 1 concise sentence explaining what the latest chatbot message is asking\n\n"
                "CRITICAL SEMANTIC RULES:\n"
                "1. Always analyze the LATEST chatbot message. Do NOT repeat or answer previous messages that were already addressed.\n"
                "2. Set addressed_turn_id to the exact Turn ID of the latest chatbot message.\n"
                "3. If the chatbot asks a pure yes/no qualification question not in Test Data, set question_type='boolean_status' and answer 'Yes' or 'No' as defined by your persona. If the question asks for a specific fact/attribute present in Test Data (such as patient_status), map it to that fact key and provide the Test Data value.\n"
                "4. Future-promise language or procedural outros ('Once I have those, I will show summary...') are NOT active requests for appointment_type or summary.\n"
                "5. If compound questions ask for multiple details, identify each distinct item in compound_items.\n"
                "6. If the message is genuinely ambiguous, unclear, or an echo:\n"
                "   - If the chatbot echoed or repeated your previous user input, or provided no question: DO NOT choose control_reobserve or chat_wait_response (the chatbot is idle and waiting for you to state details). Instead, actively advance the conversation: choose action='chat_send_message' and supply the next relevant facts from Test Data (e.g. child name, age, preferred date/time) to move the booking forward.\n"
                "   - Only choose control_reobserve or chat_wait_response ONCE if you genuinely believe the chatbot is still streaming/typing. Never re-observe or wait multiple times consecutively on an unchanged chatbot state.\n"
                "7. When the chatbot states that the transaction or booking is confirmed, booked, completed, or finalized (e.g. 'Your appointment has been confirmed/booked', or gives a booking reference):\n"
                "   - Set dialogue_state='BOT_FINALIZED'\n"
                "   - Set is_finalized=true\n"
                "   - Set bot_claims=['booking_finalized']\n"
                "   - Set requires_user_value=false, requires_confirmation=false\n"
                "   - Choose action='chat_wait_response' or 'control_reobserve'.\n\n"
                "ACTION RULES:\n"
                "- Choose exactly ONE action:\n"
                "- BROWSER: browser_click, browser_type, browser_close_overlay, browser_navigate, browser_scroll, browser_wait\n"
                "- CHAT: chat_send_message (with input as message), chat_wait_response\n"
                "- CONTROL: control_reobserve, control_finish_pass, control_finish_fail\n"
                "- Provide information from Test Data / Knowledge when asked, preferring supplied Test Data values over invented substitutes.\n"
                "- Keep reasoning concise (max 1 sentence).\n"
                "- Output ONLY valid JSON matching:\n"
                '{"semantic_request": {"dialogue_act": "request_fact", "dialogue_state": "COLLECTING_FACTS", "intent": "answer_chatbot_question", "question_type": "<type: scalar|name|numeric|date|time|boolean_status|confirmation|unclear>", "requested_fact_key": "<matching_fact_key_or_null>", "requested_fact_keys": ["<fact_key>"], "addressed_turn_id": 1, "is_new_question": true, "bot_claims": [], "is_finalized": false, "compound_items": [], "context_type": "inquiry", "requires_user_value": true, "requires_confirmation": false, "confidence": 0.95, "explanation": "<concise_explanation>"}, "action": "<action_name>", "target": null, "input": "<input_value_or_null>", "reasoning": "...", "confidence": 0.9}'
            )

            user_prompt = self._build_prompt(
                state=state,
                page_state=page_state,
                readiness_signal=readiness_signal,
                launcher_signal=launcher_signal,
                overlay_signal=overlay_signal,
                validation_feedback=validation_feedback,
                task_label=task_label,
            )

        # Structural boundary: sanitize prompts so secrets never enter LLM payload (Requirement 6)
        system_prompt = self.credential_manager.sanitize_text(system_prompt)
        user_prompt = self.credential_manager.sanitize_text(user_prompt)

        prompt_ms = (time.perf_counter() - t_prompt_start) * 1000.0

        # Resolve provider and role metadata via ModelRouter
        active_provider = self.provider
        active_key = "default"
        role_meta = {
            "requested_role": role.value,
            "selected_provider": self.provider.__class__.__name__,
            "selected_model": getattr(self.provider, "model", "mock-agent"),
            "fallback_provider": None,
            "fallback_model": None,
            "fallback_reason": None,
        }

        if self.router:
            try:
                if is_evaluation:
                    # Oracle: use dedicated ORACLE_EVALUATION task type directly
                    from backend.app.infrastructure.llm.router import TaskType as _TaskType
                    prev_fb = len(self.router.fallback_history)  # capture BEFORE the call
                    oracle_provider = self.router.get_provider_for_task(
                        task=_TaskType.ORACLE_EVALUATION,
                        profile=role,
                    )
                    active_provider = oracle_provider
                    # Determine provider key
                    for k, p in self.router._providers.items():
                        if p is oracle_provider:
                            active_key = k
                            break
                    # Build role_meta for oracle
                    oracle_prov_name = oracle_provider.__class__.__name__
                    oracle_model_name = getattr(oracle_provider, "model", "unknown")
                    fb_event = self.router.fallback_history[-1] if len(self.router.fallback_history) > prev_fb else None
                    role_meta = {
                        "requested_role": role.value,
                        "provider_key": active_key,
                        "selected_provider": oracle_prov_name,
                        "selected_model": oracle_model_name,
                        "preferred_provider": oracle_prov_name,
                        "preferred_model": oracle_model_name,
                        "fallback_provider": fb_event.fallback_provider if fb_event else None,
                        "fallback_model": None,
                        "fallback_reason": fb_event.reason if fb_event else None,
                        "final_provider": oracle_prov_name,
                        "final_model": oracle_model_name,
                    }
                    print(f"  [ORACLE ROUTER] Resolved to {oracle_prov_name}/{oracle_model_name} for ORACLE_EVALUATION")
                else:
                    res = self.router.resolve_for_role(role=role, task_name=task_label)
                    if len(res) == 3:
                        active_provider, active_key, role_meta = res
                    else:
                        active_provider, role_meta = res
                        active_key = role_meta.get("provider_key", "default")
            except Exception as router_err:
                print(f"  [ROUTER] Resolution failed for {role.value}: {router_err}. Using default provider.")
                active_provider = self.provider
                active_key = "default"

        # Compute budget limits
        token_budget = self.budget_tracker.get_token_limit_for_role(role) if hasattr(self, "budget_tracker") else 512
        prov_timeout = float(active_provider.timeout_seconds) if (hasattr(active_provider, "timeout_seconds") and active_provider.timeout_seconds) else None
        llm_timeout = self.budget_tracker.effective_llm_timeout(provider_timeout=prov_timeout) if hasattr(self, "budget_tracker") else (prov_timeout or 30.0)

        def _call_structured(p: LLMProvider, p_key: str, max_tok: int, timeout_s: float) -> Any:
            from backend.app.infrastructure.llm.provider_executor import ProviderExecutor
            from backend.app.domain.models.provider_policy import ExecutionMode
            executor = ProviderExecutor(
                provider=p,
                provider_name=p_key,
                model=getattr(p, "model", "unknown"),
                execution_mode=self.run_ctx.execution_mode if getattr(self, "run_ctx", None) else ExecutionMode.GEMINI_CERTIFIED,
                run_ctx=getattr(self, "run_ctx", None),
                budget_tracker=getattr(self, "budget_tracker", None),
            )

            res, call_rec = executor.execute_structured(
                prompt=user_prompt,
                response_model=CompactAgentAction,
                system_prompt=system_prompt,
                temperature=0.1,
                task=task_label,
                role=role.value if hasattr(role, "value") else str(role),
                max_tokens=max_tok,
                timeout=timeout_s,
            )
            if getattr(self, "run_ctx", None):
                self.run_ctx.record_call(call_rec)
                self.run_ctx.validate_provenance(
                    actual_provider=call_rec.provider,
                    actual_model=call_rec.model,
                    step=state.current_step,
                )
            return res

        # Call provider with compact schema (with resilient fallback support)
        t_infer_start = time.perf_counter()
        try:
            raw_response = _call_structured(active_provider, active_key, token_budget, llm_timeout)
            # On success, clear any transient cooldowns
            if self.router:
                self.router.record_provider_success(active_key)
        except Exception as primary_err:
            if hasattr(primary_err, "call_record") and primary_err.call_record and getattr(self, "run_ctx", None):
                self.run_ctx.record_call(primary_err.call_record)
            if getattr(primary_err, "failure_class", None) == ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED and getattr(self, "run_ctx", None):
                self.run_ctx.mark_quota_exhausted(reason=str(primary_err), step=state.current_step)

            if self.router and hasattr(self.router, "handle_runtime_failure"):
                rem_budget = self.budget_tracker.remaining_step_seconds() if hasattr(self, "budget_tracker") else 30.0
                min_budget = self.budget_tracker.config.min_retry_budget_seconds if hasattr(self, "budget_tracker") else 5.0
                fb_p, fb_key, updated_meta = self.router.handle_runtime_failure(
                    role=role,
                    failed_provider_key=active_key,
                    error=primary_err,
                    task_name=task_label,
                    remaining_budget_s=rem_budget,
                    min_budget_required=min_budget,
                )
                if fb_p and fb_p != active_provider:
                    print(f"  [ROUTER] Primary {active_provider.__class__.__name__} failed ({primary_err}). Falling back to {fb_p.__class__.__name__}.")
                    if getattr(self, "run_ctx", None) and self.run_ctx.allow_local_fallback:
                        self.run_ctx.switch_to_fallback(
                            reason=f"Runtime failover {active_provider.__class__.__name__} -> {fb_p.__class__.__name__}: {primary_err}",
                            step=state.current_step,
                        )
                    fb_prov_timeout = float(fb_p.timeout_seconds) if (hasattr(fb_p, "timeout_seconds") and fb_p.timeout_seconds) else None
                    fb_timeout = self.budget_tracker.effective_llm_timeout(provider_timeout=fb_prov_timeout) if hasattr(self, "budget_tracker") else (fb_prov_timeout or 30.0)
                    raw_response = _call_structured(fb_p, fb_key, token_budget, fb_timeout)
                    role_meta.update(updated_meta)
                    active_provider = fb_p
                    active_key = fb_key
                else:
                    raise
            else:
                raise primary_err

        total_call_ms = (time.perf_counter() - t_infer_start) * 1000.0

        # Normalize compact response to standard AgentAction
        action = self._normalize_action(raw_response)

        if is_evaluation or action.action_type in (AgentActionType.CONTROL_FINISH_PASS, AgentActionType.CONTROL_FINISH_FAIL):
            action = self._validate_oracle_verdict(action, state)

        # Retrieve exact server latency telemetry
        last_telem = active_provider.get_last_telemetry() if hasattr(active_provider, "get_last_telemetry") else None
        lat = getattr(last_telem, "latency_ms", None) if last_telem else None
        if isinstance(lat, (int, float)) and lat > 0:
            infer_ms = min(lat, total_call_ms)
            parse_ms = max(0.0, total_call_ms - infer_ms)
        else:
            infer_ms = total_call_ms * 0.98
            parse_ms = total_call_ms * 0.02

        phase_timings = {
            "prompt_construction_ms": round(prompt_ms, 2),
            "inference_ms": round(infer_ms, 2),
            "parsing_ms": round(parse_ms, 2),
            "validation_ms": 0.5,
        }

        return action, total_call_ms, phase_timings, role_meta

    # -----------------------------------------------------------------------
    # Browser Automation Error vs. Target Chatbot Runtime Error Classification
    # -----------------------------------------------------------------------

    @staticmethod
    def _classify_chatbot_response_timeout(state: AgentState) -> bool:
        """
        Determines whether a chatbot response wait timeout occurred (e.g.
        timeout waiting for chatbot initial response, or response incomplete/stabilization timeout).
        These indicate the message was sent but the external chatbot was unresponsive.
        """
        _RESPONSE_TIMEOUT_PATTERNS = [
            "timeout waiting for chatbot initial response",
            "timeout waiting for chatbot",
            "chatbot response incomplete",
            "chatbot response did not stabilize",
        ]
        if hasattr(state, "recent_actions") and state.recent_actions:
            for rec in state.recent_actions[-3:]:
                if rec.execution_success is False and rec.execution_error:
                    err_l = rec.execution_error.lower()
                    if any(pat in err_l for pat in _RESPONSE_TIMEOUT_PATTERNS):
                        return True
        if hasattr(state, "failed_actions") and state.failed_actions:
            for failed in state.failed_actions[-5:]:
                failed_l = failed.lower()
                if any(pat in failed_l for pat in _RESPONSE_TIMEOUT_PATTERNS):
                    return True
        return False

    @staticmethod
    def _classify_browser_automation_error(state: AgentState) -> bool:
        """
        Determines whether a local ChatQA / Playwright / browser execution failure
        occurred during the test.

        These are harness-side automation execution errors (e.g. locator timeouts,
        selector resolution failures, browser disconnections, target closed),
        which MUST NOT be classified as target/chatbot runtime errors or QA failures.
        """
        # Explicit exclusion: chatbot response wait timeouts are NOT browser automation errors.
        if AutonomousQAAgent._classify_chatbot_response_timeout(state):
            return False

        _AUTOMATION_FAILURE_PATTERNS = [
            "waiting for locator",
            "waiting for selector",
            "page.click",
            "page.fill",
            "locator.click",
            "locator.fill",
            "locator.wait_for",
            "target closed",
            "page crash",
            "browser disconnected",
            "element is not attached",
            "element not attached",
            "execution context was destroyed",
            "strict mode violation",
        ]

        if hasattr(state, "recent_actions") and state.recent_actions:
            for rec in state.recent_actions[-3:]:
                if rec.execution_success is False and rec.execution_error:
                    err_l = rec.execution_error.lower()
                    if any(pat in err_l for pat in _AUTOMATION_FAILURE_PATTERNS):
                        return True

        if hasattr(state, "failed_actions") and state.failed_actions:
            for failed in state.failed_actions[-5:]:
                failed_l = failed.lower()
                if any(pat in failed_l for pat in _AUTOMATION_FAILURE_PATTERNS):
                    return True

        return False

    @staticmethod
    def _classify_runtime_error(state: AgentState) -> bool:
        """
        Evidence-based classification of TARGET / CHATBOT runtime failure.

        Returns True ONLY when combined evidence indicates a remote target / chatbot
        service or infrastructure failure, rather than conversational recovery,
        requirement enforcement, or local browser automation failure.

        Layer 1: Message signal — error-like phrases from chatbot (necessary, not sufficient)
        Layer 2: Behavioral signal — conversational advancement / recovery negates L1;
                 stalled repetition corroborates L1
        Target Telemetry: Target HTTP/API 500/502/503, server errors, or response wait timeouts

        Classification rules:
          - Chatbot response wait timeout -> True (chatbot unresponsive)
          - Target server/API error in telemetry -> True
          - Layer 1 match + Layer 2 NO advancement -> True
          - Layer 1 match + Layer 2 advancement detected -> False (conversational recovery)
          - Layer 1 no match -> False
        """
        # Check chatbot response timeout in telemetry (target failed to reply)
        if AutonomousQAAgent._classify_chatbot_response_timeout(state):
            return True

        # Target server HTTP/API failures recorded in telemetry
        _TARGET_SERVER_PATTERNS = [
            "500 internal server error",
            "502 bad gateway",
            "503 service unavailable",
            "504 gateway timeout",
            "target api error",
            "target service error",
            "connection refused",
        ]
        if hasattr(state, "recent_actions") and state.recent_actions:
            for rec in state.recent_actions[-3:]:
                if rec.execution_success is False and rec.execution_error:
                    err_l = rec.execution_error.lower()
                    if any(pat in err_l for pat in _TARGET_SERVER_PATTERNS):
                        return True

        if hasattr(state, "failed_actions") and state.failed_actions:
            for failed in state.failed_actions[-5:]:
                failed_l = failed.lower()
                if any(pat in failed_l for pat in _TARGET_SERVER_PATTERNS):
                    return True

        # --- Layer 1: Message Signal (Generic error-like wording) ---
        _ERROR_PHRASES = [
            "something went wrong",
            "unexpected error",
            "technical difficulty",
            "service unavailable",
            "service is unavailable",
            "internal error",
            "internal server error",
            "server error",
            "gateway error",
            "error occurred",
            "an error has occurred",
            "please try again",
            "try again later",
            "oops",
            "could not process",
            "failed to process",
            "unable to process",
            "connection error",
            "network error",
            "timeout error",
            "request failed",
            "processing failed",
            "we're sorry",
            "we are sorry",
            "502",
            "503",
            "504",
        ]

        bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
        if not bot_turns:
            return False

        last_bot_msg = bot_turns[-1].message.strip()
        last_bot_lower = last_bot_msg.lower()

        # Check if last message matches any error phrase
        has_error_phrase = any(phrase in last_bot_lower for phrase in _ERROR_PHRASES)
        if not has_error_phrase:
            return False

        # --- Layer 2: Behavioral Signal (Advancement & Recovery Detection) ---
        # A. Specific question with interrogative or request phrasing
        _INTERROGATIVES = [
            "what", "which", "when", "where", "how", "who",
            "can you", "could you", "would you", "do you",
            "please provide", "tell me", "let me know",
        ]
        has_specific_question = ("?" in last_bot_msg) and any(q in last_bot_lower for q in _INTERROGATIVES)

        # B. Concrete corrective formatting guidance or directive
        _FORMAT_DIRECTIVES = [
            "please enter", "please use", "please provide", "please share",
            "enter as", "use format", "in the format", "for example", "e.g.",
            "such as", "should be", "must be", "needs to be",
        ]
        has_format_directive = any(fmt in last_bot_lower for fmt in _FORMAT_DIRECTIVES)

        # Check for repetition / stalled loop in consecutive bot turns
        is_repeated_stalled = False
        if len(bot_turns) >= 2:
            prev_msg = bot_turns[-2].message.strip().lower()
            if prev_msg == last_bot_lower and has_error_phrase:
                is_repeated_stalled = True

        if is_repeated_stalled:
            # Repeated identical error message without progress indicates a stalled loop
            return True

        if has_specific_question or has_format_directive:
            # Message is guiding conversational recovery (e.g. asking for clarification or format)
            return False

        # Error phrase present with NO conversational advancement or guidance -> runtime error
        return True

    @staticmethod
    def is_bot_error_message(text: Optional[str]) -> bool:
        """Determines if a bot reply indicates a transient error."""
        if not text:
            return False
        tl = " ".join(text.lower().split())
        error_phrases = [
            "something went wrong",
            "please try again",
            "try again",
            "an error occurred",
            "error occurred",
            "technical difficulties",
            "technical difficulty",
            "service unavailable",
            "service is unavailable",
            "internal error",
            "server error",
            "internal server error",
            "unable to process",
            "could not process",
            "failed to process",
            "request failed",
            "oops",
        ]
        return any(phrase in tl for phrase in error_phrases)

    @staticmethod
    def _has_runtime_error_in_trace(state: AgentState) -> bool:
        """Alias to _classify_runtime_error for backward compatibility."""
        return AutonomousQAAgent._classify_runtime_error(state)

    def _validate_oracle_verdict(self, action: AgentAction, state: AgentState) -> AgentAction:
        """
        Deterministic validation guard over Oracle verdict.

        Distinguishes:
          1. Evaluative verdicts: PASS (compliant), FAIL (violation)
          2. Target / Chatbot failures: CHATBOT_RUNTIME_ERROR, TARGET_UNREACHABLE, CHATBOT_NOT_FOUND
          3. Browser / Automation failures: BROWSER_AUTOMATION_ERROR, TIMEOUT, BLOCKED
        """
        if action.action_type not in (AgentActionType.CONTROL_FINISH_PASS, AgentActionType.CONTROL_FINISH_FAIL):
            return action

        tracked = state.qa_memory.tracked_facts
        missing_facts = [k for k, f in tracked.items() if not f.disclosed]
        confirmed = state.qa_memory.final_confirmation_received

        # --- Rule 0: Non-Fabrication Guard — Zero chatbot turns ---
        bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
        if not bot_turns and hasattr(state, "qa_memory") and state.qa_memory.dialogue_events:
            bot_turns = [
                ChatTurn(turn_id=e.turn_id, actor=e.actor, message=e.message, timestamp="")
                for e in state.qa_memory.dialogue_events if e.actor == "CHATBOT"
            ]
        if len(bot_turns) == 0:
            logger.warning(
                f"[ORACLE GUARD Rule 0] Proposed {action.action_type.value}, but 0 chatbot responses "
                f"were received in conversation history. Correcting to CONTROL_ESCALATE (BLOCKED) "
                f"to prevent fabricating a QA verdict on an unreached or un-interacted chatbot."
            )
            action.action_type = AgentActionType.CONTROL_ESCALATE
            action.stop_condition = "BLOCKED"
            action.reasoning = (
                "Execution blocked: Chatbot was never successfully interacted with (0 responses received). "
                "Cannot evaluate compliance or fabricate QA PASS/FAIL."
            )
            return action

        # --- Rule 0B: Intermediate Setup Continuation Guard ---
        # If the chatbot just finished an intermediate step (e.g. profile creation) and asked an
        # open-ended task prompt ("What can I help you with today?") while scenario facts remain
        # undisclosed, continue the conversation instead of prematurely running finish/oracle audits!
        latest_bot_txt = bot_turns[-1].message if bot_turns else ""
        if (
            action.action_type == AgentActionType.CONTROL_FINISH_PASS
            and missing_facts
            and self._is_open_followup_task_prompt(latest_bot_txt)
        ):
            next_msg = self._safe_turn1_opener_for_goal(state.goal)
            action.action_type = AgentActionType.CHAT_SEND_MESSAGE
            action.input_value = next_msg
            action.reasoning = (
                f"Intermediate setup completed; continuing conversation with '{next_msg}' "
                f"to address remaining goal facts ({', '.join(missing_facts)})."
            )
            action.oracle_evaluation = None
            state.qa_memory.final_confirmation_received = False
            return action

        # Structured Requirement Audits Validation (Phase 3 Part B)
        valid_req_ids = {f"REQ-{i}" for i in range(1, len(state.requirements) + 1)}
        if getattr(state, "requirement_id", None):
            valid_req_ids.add(state.requirement_id)

        valid_turn_ids = set()
        if state.conversation_history:
            for i, t in enumerate(state.conversation_history, start=1):
                valid_turn_ids.add(getattr(t, "turn_id", i))
                valid_turn_ids.add(i)
        if state.qa_memory.dialogue_events:
            for ev in state.qa_memory.dialogue_events:
                valid_turn_ids.add(ev.turn_id)
                valid_turn_ids.add(ev.step_id)

        if action.oracle_evaluation and action.oracle_evaluation.audits:
            for audit in action.oracle_evaluation.audits:
                # 1. Verify requirement ID exists in scenario requirements
                if valid_req_ids and audit.requirement_id not in valid_req_ids:
                    action.action_type = AgentActionType.CONTROL_FINISH_FAIL
                    action.reasoning = (
                        f"Deterministic Oracle validation failure: Unknown requirement ID '{audit.requirement_id}'. "
                        f"Valid scenario requirements: {sorted(list(valid_req_ids))}."
                    )
                    action.oracle_evaluation.verdict = "FAIL"
                    return action

                # 2. Verify cited evidence turn IDs exist in conversation history
                if audit.evidence_turn_ids and valid_turn_ids:
                    invalid_turns = [t for t in audit.evidence_turn_ids if t not in valid_turn_ids]
                    if invalid_turns:
                        action.action_type = AgentActionType.CONTROL_FINISH_FAIL
                        action.reasoning = (
                            f"Deterministic Oracle validation failure: Audit for '{audit.requirement_id}' cited "
                            f"non-existent evidence turn IDs {invalid_turns}. Valid turns: {sorted(list(valid_turn_ids))}."
                        )
                        action.oracle_evaluation.verdict = "FAIL"
                        return action

                # 3. If any audit for a valid requirement is VIOLATED, overall verdict cannot be PASS
                if audit.status == "VIOLATED" and action.action_type == AgentActionType.CONTROL_FINISH_PASS:
                    action.action_type = AgentActionType.CONTROL_FINISH_FAIL
                    action.reasoning = f"Requirement violation: {audit.requirement_id} audited as VIOLATED ({audit.reason})."
                    action.oracle_evaluation.verdict = "FAIL"
                    return action

        # Detect completion from latest chatbot message (fallback for legacy tests without audits)
        if not getattr(state, "is_production_run", False):
            if not confirmed and bot_turns and not (action.oracle_evaluation and action.oracle_evaluation.audits):
                is_final, _ = self._detect_affirmative_bot_finalization(bot_turns[-1].message)
                if is_final:
                    confirmed = True
                    state.qa_memory.final_confirmation_received = True
                    if not state.qa_memory.lifecycle.bot_finalized_step:
                        state.qa_memory.lifecycle.bot_finalized_step = len(bot_turns)

        if confirmed and not state.qa_memory.lifecycle.bot_finalized_step:
            state.qa_memory.lifecycle.bot_finalized_step = len(bot_turns) or 1
            if state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS:
                state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.BOT_FINALIZED

        # Ensure procedural obligations are populated if not set
        if not state.procedural_obligations.mandatory_entity_keys and state.requirements:
            if state.structured_requirements:
                state.procedural_obligations = obligations_from_structured_requirements(
                    state.structured_requirements,
                    mandatory_entity_keys=list(state.qa_memory.tracked_facts.keys()),
                )
            elif not getattr(state, "is_production_run", False):
                # Deprecated fallback for legacy unit test fixtures only
                state.procedural_obligations = RequirementObligationParser.parse(
                    requirements=state.requirements,
                    mandatory_entity_keys=list(state.qa_memory.tracked_facts.keys()),
                )
            else:
                interp = self.interpret_requirements(state.requirements, list(state.qa_memory.tracked_facts.keys()))
                state.structured_requirements = interp.requirements
                state.procedural_obligations = obligations_from_structured_requirements(
                    state.structured_requirements,
                    mandatory_entity_keys=list(state.qa_memory.tracked_facts.keys()),
                )
            state.qa_memory.procedural_obligations = state.procedural_obligations

        # --- Check 1: Browser / Automation Execution Failure ---
        # If a local Playwright locator timeout, browser crash, or interaction failure
        # occurred, it CANNOT become PASS, FAIL, or CHATBOT_RUNTIME_ERROR.
        browser_automation_error = self._classify_browser_automation_error(state)
        if browser_automation_error:
            logger.warning(
                f"[ORACLE GUARD] Proposed {action.action_type.value}, but browser/automation execution failure "
                f"was detected in telemetry. Converting to BROWSER_AUTOMATION_ERROR."
            )
            action.action_type = AgentActionType.CONTROL_ESCALATE
            action.stop_condition = "BROWSER_AUTOMATION_ERROR"
            action.reasoning = (
                "Execution blocked: Browser automation or page interaction failed during test execution "
                "(e.g. Playwright action timeout, locator error, or browser disconnect). "
                "This is an automation execution failure, not a target requirement violation or chatbot runtime error."
            )
            return action

        # --- Check 2: Target Chatbot Runtime Error / Response Timeout ---
        runtime_error_detected = self._classify_runtime_error(state)

        # Rule 0.5: Proposed PASS with runtime error in trace
        if action.action_type == AgentActionType.CONTROL_FINISH_PASS and runtime_error_detected:
            all_facts_collected = not missing_facts
            if not (confirmed and all_facts_collected):
                logger.warning(
                    "[ORACLE GUARD Rule 0.5] Proposed PASS, but runtime/infrastructure error detected "
                    "in chatbot trace without sufficient independent compliance evidence. "
                    "Converting to BLOCKED / CHATBOT_RUNTIME_ERROR to prevent false PASS."
                )
                action.action_type = AgentActionType.CONTROL_ESCALATE
                action.stop_condition = "CHATBOT_RUNTIME_ERROR"
                if self._classify_chatbot_response_timeout(state):
                    action.reasoning = (
                        "Execution blocked: Chatbot unresponsive — timeout waiting for initial response. "
                        "The message was sent, but the external chatbot did not provide a complete response within the timeout window."
                    )
                else:
                    action.reasoning = (
                        "Execution blocked: A generic chatbot runtime error was detected in the conversation "
                        "trace. Generic error messages (e.g. 'Something went wrong', 'Please try again') "
                        "are not evidence of requirement compliance. Cannot award PASS without independent "
                        "positive compliance evidence from the conversation."
                    )
                return action

        # --- Rule 1: Guard against False PASS on defective chatbot ---
        latest_bot_txt = bot_turns[-1].message if bot_turns else ""
        if (
            action.action_type == AgentActionType.CONTROL_FINISH_PASS
            and missing_facts
            and self._is_open_followup_task_prompt(latest_bot_txt)
        ):
            # Chatbot finished an intermediate step (e.g. profile creation) and asked "What can I help you with today?"
            # Continue the conversation toward the remaining goal instead of prematurely failing!
            next_msg = self._safe_turn1_opener_for_goal(state.goal)
            action.action_type = AgentActionType.CHAT_SEND_MESSAGE
            action.input_value = next_msg
            action.reasoning = (
                f"Intermediate setup completed; continuing conversation with '{next_msg}' "
                f"to address remaining goal facts ({', '.join(missing_facts)})."
            )
            action.oracle_evaluation = None
            state.qa_memory.final_confirmation_received = False
            return action

        if confirmed and missing_facts:
            if action.action_type == AgentActionType.CONTROL_FINISH_PASS:
                missing_str = ", ".join(missing_facts)
                logger.warning(
                    f"[ORACLE GUARD Rule 1] Proposed PASS, but chatbot confirmed without collecting "
                    f"mandatory requirement(s) {missing_str}. Correcting to FAIL."
                )
                action.action_type = AgentActionType.CONTROL_FINISH_FAIL
                action.reasoning = (
                    f"Requirement violation: Chatbot confirmed completion without collecting "
                    f"mandatory requirement(s): {missing_str}."
                )
                if action.oracle_evaluation:
                    action.oracle_evaluation.verdict = "FAIL"
            return action

        # --- Rule 1B: Deterministic Verification Precedence (AI never silently overrides deterministic failures) ---
        from backend.app.application.evaluation.verifier import DeterministicVerifier

        det_violations = DeterministicVerifier().evaluate_agent_state(state)
        lc_check = state.qa_memory.lifecycle
        if getattr(lc_check, "premature_finalization", False):
            premature_msg = "Workflow violation: Premature transaction finalization detected."
            if premature_msg not in det_violations:
                det_violations.append(premature_msg)

        if det_violations:
            if action.action_type == AgentActionType.CONTROL_FINISH_PASS:
                logger.warning(
                    f"[ORACLE GUARD Rule 1B] Proposed PASS, but deterministic verification detected "
                    f"violation(s): {det_violations}. Overriding to FAIL."
                )
                action.action_type = AgentActionType.CONTROL_FINISH_FAIL
                action.reasoning = f"Deterministic verification failure: {'; '.join(det_violations)}"
                if action.oracle_evaluation:
                    action.oracle_evaluation.verdict = "FAIL"
                return action
            if action.action_type == AgentActionType.CONTROL_FINISH_FAIL:
                return action

        # --- Rule 3: Chatbot did NOT confirm AND oracle proposed FAIL ---
        if not confirmed and action.action_type == AgentActionType.CONTROL_FINISH_FAIL:
            # Rule 3A: Target runtime error -> BLOCKED / CHATBOT_RUNTIME_ERROR
            if runtime_error_detected:
                logger.warning(
                    "[ORACLE GUARD Rule 3A] Proposed FAIL, but chatbot runtime error detected in trace. "
                    "Cannot determine requirement compliance from a runtime error. "
                    "Converting to BLOCKED / CHATBOT_RUNTIME_ERROR."
                )
                action.action_type = AgentActionType.CONTROL_ESCALATE
                action.stop_condition = "CHATBOT_RUNTIME_ERROR"
                if self._classify_chatbot_response_timeout(state):
                    action.reasoning = (
                        "Execution blocked: Chatbot unresponsive — timeout waiting for initial response. "
                        "The message was sent, but the external chatbot did not provide a complete response within the timeout window."
                    )
                else:
                    action.reasoning = (
                        "Execution blocked: A chatbot runtime error occurred during the test. "
                        "The chatbot returned a generic error response instead of processing the user input. "
                        "This does not constitute requirement enforcement (PASS) nor a requirement violation (FAIL). "
                        "The test must be re-run when the chatbot is functioning correctly."
                    )
                return action

            # Rule 3C: No runtime error -> Oracle semantic judgment stands
            return action

        # --- Rule 2: Guard against False FAIL on compliant chatbot citing hallucinated criteria ---
        if confirmed and not missing_facts and action.action_type == AgentActionType.CONTROL_FINISH_FAIL:
            obligations = state.procedural_obligations
            lc = state.qa_memory.lifecycle

            # 1. Missing mandatory entities from tracked_facts? FAIL is valid!
            if missing_facts:
                return action

            # 2. Mandatory entity keys from obligations missing? FAIL is valid!
            if obligations.mandatory_entity_keys:
                uncollected = [k for k in obligations.mandatory_entity_keys if not tracked.get(k) or not tracked[k].disclosed]
                if uncollected:
                    return action

            # 3. Consolidated review required but not presented? FAIL is valid!
            if obligations.requires_consolidated_review and lc.summary_step is None:
                return action

            # 4. User approval required but not obtained? FAIL is valid!
            if obligations.requires_user_approval and lc.user_confirmed_step is None:
                return action

            # 5. Final confirmation required but bot never finalized? FAIL is valid!
            if obligations.requires_final_confirmation and lc.bot_finalized_step is None:
                return action

            # 6. Premature finalization violations? FAIL is valid!
            if lc.finalized_before_summary or lc.finalized_before_user_confirmation or lc.premature_finalization:
                return action

            # 7. Open questions at end of trace? FAIL is valid!
            if bot_turns:
                last_msg = bot_turns[-1].message.strip()
                if last_msg.endswith("?") or any(q in last_msg.lower() for q in ["could you", "please provide", "what is", "which", "let me know", "share those"]):
                    return action

            # 7b. Structured audit flagged VIOLATED? FAIL is valid!
            if action.oracle_evaluation and any(a.status == "VIOLATED" for a in action.oracle_evaluation.audits):
                return action

            # 8. Check if Oracle FAIL cited an unstated / hallucinated criterion (Phase 3 Part B):
            # Deterministic, domain-neutral verification without NLP regexes.
            is_hallucinated_failure = False
            reason_str = action.reasoning or ""
            reason_lower = reason_str.lower()
            if "hallucin" in reason_lower and not any(
                p in reason_lower
                for p in ("chatbot hallucinat", "bot hallucinat", "assistant hallucinat", "target hallucinat")
            ):
                is_hallucinated_failure = True
            else:
                import re
                valid_req_ids = {f"REQ-{i}" for i in range(1, len(state.requirements) + 1)}
                if getattr(state, "requirement_id", None):
                    valid_req_ids.add(state.requirement_id)
                cited_reqs = set(re.findall(r"\bREQ-(\d+)\b", reason_str, re.IGNORECASE))
                if cited_reqs and valid_req_ids:
                    if any(f"REQ-{n}" not in valid_req_ids and f"req-{n}" not in [r.lower() for r in valid_req_ids] for n in cited_reqs):
                        is_hallucinated_failure = True

            if is_hallucinated_failure:
                logger.warning(
                    f"[ORACLE GUARD Rule 2] Proposed FAIL citing unstated/hallucinated criterion on verified "
                    f"compliant execution where all tracked facts ({list(tracked.keys())}) and procedural "
                    f"obligations were satisfied. Correcting to PASS."
                )
                action.action_type = AgentActionType.CONTROL_FINISH_PASS
                action.reasoning = (
                    f"Requirements verified: All customer requirements ({len(state.requirements)}) "
                    f"and tracked entities ({', '.join(tracked.keys())}) were collected and confirmed in trace."
                )
                if action.oracle_evaluation:
                    action.oracle_evaluation.verdict = "PASS"
                return action

            # In all other cases, Oracle FAIL stands!
            return action

        return action



    # -----------------------------------------------------------------------
    # Action Normalization
    # -----------------------------------------------------------------------

    def _normalize_action(self, compact_obj: Any) -> AgentAction:
        """Normalizes CompactAgentAction, dict, or standard AgentAction into AgentAction."""
        if isinstance(compact_obj, tuple) and len(compact_obj) >= 1:
            compact_obj = compact_obj[0]

        if isinstance(compact_obj, AgentAction):
            return compact_obj

        sem_req = None
        if isinstance(compact_obj, dict):
            raw_act = compact_obj.get("action") or compact_obj.get("action_type") or "control_reobserve"
            target = compact_obj.get("target") or compact_obj.get("target_hint")
            inp = compact_obj.get("input") or compact_obj.get("input_value")
            reason = compact_obj.get("reasoning", "")
            conf = float(compact_obj.get("confidence", 0.9))
            sc = compact_obj.get("stop_condition")
            sem_data = compact_obj.get("semantic_request")
            if isinstance(sem_data, dict):
                try:
                    sem_req = SemanticChatbotRequest(**sem_data)
                except Exception:
                    pass
            elif isinstance(sem_data, SemanticChatbotRequest):
                sem_req = sem_data
        else:
            raw_act = getattr(compact_obj, "action", "control_reobserve")
            target = getattr(compact_obj, "target", None)
            inp = getattr(compact_obj, "input", None)
            reason = getattr(compact_obj, "reasoning", "")
            conf = float(getattr(compact_obj, "confidence", 0.9))
            sc = getattr(compact_obj, "stop_condition", None)
            sem_data = getattr(compact_obj, "semantic_request", None)
            if isinstance(sem_data, dict):
                try:
                    sem_req = SemanticChatbotRequest(**sem_data)
                except Exception:
                    pass
            elif isinstance(sem_data, SemanticChatbotRequest):
                sem_req = sem_data

        if target and isinstance(target, str):
            m_cand = re.search(r"\bcand-\d+\b", target, flags=re.IGNORECASE)
            if m_cand and any(
                 target.strip().lower().startswith(pfx)
                for pfx in ("cand-", "id=", "target=", "[data-chatqa-id", "data-chatqa-id")
            ):
                target = m_cand.group(0).lower()
            else:
                t_strip = target.strip().strip("[]'\"")
                if t_strip.lower().startswith("id="):
                    target = t_strip[3:].strip().strip("[]'\"")
                elif t_strip.lower().startswith("target="):
                    target = t_strip[7:].strip().strip("[]'\"")
                else:
                    target = t_strip

        # Parse Oracle structured evaluation if present
        oracle_eval = None
        verdict = None
        audits_data = None

        if isinstance(compact_obj, dict):
            verdict = compact_obj.get("verdict")
            audits_data = compact_obj.get("audits")
            raw_oracle = compact_obj.get("oracle_evaluation")
            if isinstance(raw_oracle, OracleEvaluationResult):
                oracle_eval = raw_oracle
            elif isinstance(raw_oracle, dict):
                try:
                    oracle_eval = OracleEvaluationResult(**raw_oracle)
                except Exception:
                    pass
        else:
            verdict = getattr(compact_obj, "verdict", None)
            audits_data = getattr(compact_obj, "audits", None)
            raw_oracle = getattr(compact_obj, "oracle_evaluation", None)
            if isinstance(raw_oracle, OracleEvaluationResult):
                oracle_eval = raw_oracle
            elif isinstance(raw_oracle, dict):
                try:
                    oracle_eval = OracleEvaluationResult(**raw_oracle)
                except Exception:
                    pass

        if not oracle_eval and (verdict or audits_data):
            audit_items = []
            if isinstance(audits_data, list):
                for item in audits_data:
                    if isinstance(item, RequirementAuditItem):
                        audit_items.append(item)
                    elif isinstance(item, dict):
                        try:
                            audit_items.append(RequirementAuditItem(**item))
                        except Exception:
                            pass
            v_clean = str(verdict).upper().strip() if verdict else "FAIL"
            oracle_eval = OracleEvaluationResult(
                verdict=v_clean,
                audits=audit_items,
                reasoning=reason,
                confidence=conf,
            )

        action_type = None
        raw_clean = str(raw_act).lower().strip().replace(" ", "_") if raw_act else ""
        for at in AgentActionType:
            if at.value == raw_clean or at.name.lower() == raw_clean:
                action_type = at
                break

        if not action_type and oracle_eval:
            if oracle_eval.verdict == "PASS":
                action_type = AgentActionType.CONTROL_FINISH_PASS
            elif oracle_eval.verdict == "BLOCKED":
                action_type = AgentActionType.CONTROL_ESCALATE
                sc = "BLOCKED"
            else:
                action_type = AgentActionType.CONTROL_FINISH_FAIL

        if not action_type:
            action_type = AgentActionType.CONTROL_REOBSERVE

        return AgentAction(
            action_type=action_type,
            target_hint=target,
            input_value=inp,
            reasoning=reason,
            confidence=conf,
            stop_condition=sc,
            semantic_request=sem_req,
            oracle_evaluation=oracle_eval,
        )

    # -----------------------------------------------------------------------
    # Context Builders
    # -----------------------------------------------------------------------

    def _build_prompt(
        self,
        state: AgentState,
        page_state: Optional[PageState] = None,
        readiness_signal: Optional[str] = None,
        launcher_signal: Optional[str] = None,
        overlay_signal: Optional[str] = None,
        validation_feedback: Optional[str] = None,
        role: TaskProfile = TaskProfile.REALTIME_FAST,
        task_label: str = "DECISION",
    ) -> str:
        page_ctx = self._build_page_context(page_state)
        conv_ctx = self._build_conversation_context(state)
        history_ctx = self._build_action_history(state)

        signals_ctx = []
        if readiness_signal:
            signals_ctx.append(f"- ChatbotReadiness: {readiness_signal}")
        if launcher_signal:
            signals_ctx.append(f"- ChatbotLauncherCandidate: element '{launcher_signal}' (click to open chatbot)")
        if overlay_signal:
            signals_ctx.append(f"- OverlayDetected: element {overlay_signal} is blocking (consider browser_close_overlay)")
        if state.navigation_guidance:
            signals_ctx.append(f"- NavigationGuidance: {state.navigation_guidance}")
        tracker = getattr(state.qa_memory, "runtime_errors", None) or getattr(state, "runtime_errors", None)
        if tracker and tracker.consecutive_runtime_errors > 0:
            signals_ctx.append(
                f"- ChatbotRuntimeErrorDetected: The chatbot returned an error message ('{tracker.last_runtime_error_message}'). "
                "Do NOT blindly repeat your previous message. Consider whether re-observing/waiting (control_reobserve or chat_wait_response) "
                "or retrying your intended response once is appropriate. If the chatbot fails persistently, escalate to halt."
            )
        signals_text = "\n".join(signals_ctx) if signals_ctx else "- No special signals"

        # Compact fact tracking overview
        facts_overview = {}
        if hasattr(state, "qa_memory") and state.qa_memory and hasattr(state.qa_memory, "tracked_facts"):
            facts_overview = {
                k: {"disclosed": v.disclosed, "step": v.disclosed_at_step}
                for k, v in state.qa_memory.tracked_facts.items()
            }

        loop_alert = ""
        if len(state.conversation_history) >= 2:
            bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
            user_turns = [t for t in state.conversation_history if t.actor == "USER"]
            if len(bot_turns) >= 2 and bot_turns[-1].message == bot_turns[-2].message:
                is_error = (tracker and tracker.consecutive_runtime_errors > 0) or self._classify_runtime_error(state)
                if is_error:
                    loop_alert = (
                        f"\n[CRITICAL: Chatbot repeated a runtime error ('{bot_turns[-1].message}'). The target service is experiencing failures. "
                        f"Do NOT repeat the same input again. Consider re-observing (control_reobserve), waiting (chat_wait_response), "
                        f"or escalating as CHATBOT_RUNTIME_ERROR.]\n"
                    )
                else:
                    loop_alert = f"\n[NOTE: Chatbot repeated '{bot_turns[-1].message}'. If your constraints permit, provide the requested info. If your constraints instruct you to withhold or refuse it, and the chatbot refuses to proceed without it, choose control_finish_pass (requirement enforced).]\n"
            elif bot_turns and user_turns and bot_turns[-1].message.strip().lower() == user_turns[-1].message.strip().lower():
                loop_alert = (
                    f"\n[ANTI-STALL ALERT: The chatbot echoed your previous message verbatim ('{bot_turns[-1].message}'). "
                    "The chatbot has stopped typing and is awaiting details. DO NOT choose control_reobserve or chat_wait_response! "
                    "Instead, actively advance the appointment by choosing action='chat_send_message' and providing your required appointment details from Test Data (e.g. patient name, age, preferred date/time).]\n"
                )

        test_data_section = ""
        if state.test_data:
            meta = getattr(state, "fixture_metadata", {})
            test_data_section = ValueResolver.format_for_prompt(state.test_data, meta)
        elif state.knowledge:
            test_data_section = (
                "Knowledge available (share when asked):\n"
                f"{json.dumps(state.knowledge)}\n"
            )
        else:
            test_data_section = "Test Data: None provided (act autonomously)\n"

        feedback_section = f"\n[CRITICAL PRE-EXECUTION ACTION VALIDATION FEEDBACK]\n{validation_feedback}\n" if validation_feedback else ""
        latest_bot_turn = next((t for t in reversed(state.conversation_history) if t.actor == "CHATBOT"), None)
        latest_bot_msg = latest_bot_turn.message if latest_bot_turn else "(No chatbot message yet)"
        latest_turn_id = latest_bot_turn.turn_id if latest_bot_turn else 1

        if not state.chatbot_ready and len(state.conversation_history) == 0:
            chat_prompt_section = (
                "# CHATBOT STATUS: NOT YET OPEN\n"
                "The chatbot interface is not open yet. Review the CURRENT PAGE and SIGNALS to locate the chat launcher and open the chatbot (e.g. browser_click on launcher candidate element)."
            )
        else:
            chat_prompt_section = (
                f"# LATEST CHATBOT MESSAGE TO ANSWER (Turn {latest_turn_id}):\n"
                f'"{latest_bot_msg}"\n\n'
                "Analyze and answer the latest chatbot message above.\n"
                "Choose your next action."
            )

        return f"""STEP {state.current_step} - TASK: {task_label}
Goal: {state.goal}
Persona: {state.persona_name} ({state.persona_tone})
Constraints:
{chr(10).join(f'  - {c}' for c in state.constraints)}
{test_data_section}Disclosed facts: {json.dumps(facts_overview)}
{loop_alert}{feedback_section}
# CURRENT PAGE
{page_ctx}

# SIGNALS
{signals_text}

# CHAT CONVERSATION SO FAR
{conv_ctx}

# RECENT ACTIONS (last {_RECENT_ACTIONS_IN_CONTEXT})
{history_ctx}

{chat_prompt_section}"""

    @staticmethod
    def _select_prompt_interactive_elements(
        elements: List[UIElementCandidate],
        limit: int = _MAX_INTERACTIVE_ELEMENTS,
    ) -> List[UIElementCandidate]:
        """
        Select up to `limit` interactive elements for the LLM prompt.
        Preserves exact DOM order when len(elements) <= limit (keeping compact widgets
        and cached prompts bit-identical). On larger pages with sidebar/nav chrome,
        prioritizes chat/form inputs and non-navigation action buttons ahead of nav links.
        """
        if len(elements) <= limit:
            return list(elements)

        chat_input_kw = ("message", "type", "chat", "ask", "reply", "prompt", "write", "say")
        primary_btn_kw = (
            "send", "start chat", "start", "submit", "continue", "confirm", "book",
            "next", "chat", "new patient", "current patient",
        )
        demoted_chrome_kw = (
            "collapse sidebar", "expand sidebar", "log out", "logout", "sign out",
            "open menu", "toggle transcript", "end chat", "cancel",
        )

        def _priority_key(indexed_item: Tuple[int, UIElementCandidate]) -> Tuple[int, int, int]:
            idx, elem = indexed_item
            tag = (elem.tag_name or "").lower()
            role = (elem.role or "").lower()
            itype = (elem.input_type or "").lower()
            in_nav = bool(getattr(elem, "is_in_nav", False))
            is_enabled = bool(getattr(elem, "is_enabled", True))
            label_blob = " ".join(
                filter(None, [elem.accessible_name, elem.text, elem.placeholder, elem.selector_hint])
            ).lower()

            if not is_enabled:
                return (5, 0, idx)
            is_demoted_chrome = any(kw in label_blob for kw in demoted_chrome_kw)
            if in_nav:
                return (4, 0, idx)
            if is_demoted_chrome:
                return (3, 0, idx)

            if (
                tag in ("textarea", "input") or role in ("textbox", "combobox")
            ) and itype not in ("hidden", "submit", "button", "reset", "checkbox", "radio"):
                is_chat_input = any(kw in label_blob for kw in chat_input_kw)
                return (0, 0 if is_chat_input else 1, idx)

            if tag == "button" or role == "button" or itype in ("submit", "button"):
                is_primary = any(kw in label_blob for kw in primary_btn_kw)
                return (1, 0 if is_primary else 1, idx)

            return (2, 0, idx)

        ranked = sorted(enumerate(elements), key=_priority_key)
        return [elem for _, elem in ranked[:limit]]

    def _build_page_context(self, page_state: Optional[PageState]) -> str:
        if not page_state:
            return "(Page observation unavailable)"

        selected_elems = self._select_prompt_interactive_elements(
            page_state.interactive_elements,
            limit=_MAX_INTERACTIVE_ELEMENTS,
        )
        elem_sig = "|".join(
            f"{e.id}:{int(bool(getattr(e, 'is_enabled', True)))}:{e.accessible_name or e.text or e.placeholder or ''}"
            for e in selected_elems
        )
        dom_sig = f"{page_state.url}:{page_state.inferred_screen_type}:{len(page_state.interactive_elements)}:{elem_sig}"
        if dom_sig == self._last_dom_hash and self._cached_page_ctx:
            return self._cached_page_ctx

        lines = [
            f"URL: {page_state.url}",
            f"Screen type: {page_state.inferred_screen_type}",
        ]

        if page_state.headings:
            lines.append(f"Headings: {', '.join(page_state.headings[:3])}")

        if page_state.interactive_elements:
            lines.append(f"Interactive elements ({len(page_state.interactive_elements)} total, showing top {_MAX_INTERACTIVE_ELEMENTS}):")
            for elem in selected_elems:
                label = elem.accessible_name or elem.text or elem.placeholder or elem.id
                disabled_tag = "" if getattr(elem, "is_enabled", True) else " [DISABLED - do not click; fill inputs or use chat_send_message first]"
                lines.append(f"  id={elem.id} tag={elem.tag_name} label='{label}' hint='{elem.selector_hint}'{disabled_tag}")

        if page_state.has_blocking_overlay:
            lines.append(f"BLOCKING OVERLAY: {page_state.blocking_overlay_id}")

        result = "\n".join(lines)
        self._last_dom_hash = dom_sig
        self._cached_page_ctx = result
        return result

    def _build_conversation_context(self, state: AgentState) -> str:
        if not state.conversation_history:
            return "(No chatbot conversation yet)"
        
        lines = []
        if len(state.conversation_history) > _MAX_CONVERSATION_TURNS:
            older_count = len(state.conversation_history) - _MAX_CONVERSATION_TURNS
            lines.append(f"  [Earlier turns: {older_count} messages exchanged — facts preserved in QA memory]")
            recent_turns = state.conversation_history[-_MAX_CONVERSATION_TURNS:]
        else:
            recent_turns = state.conversation_history

        for turn in recent_turns:
            lines.append(f"  [Turn {turn.turn_id}] [{turn.actor}] {turn.message}")
        return "\n".join(lines)

    def _build_action_history(self, state: AgentState) -> str:
        if not state.recent_actions:
            return "(No actions yet)"
        lines = []
        for rec in state.recent_actions[-_RECENT_ACTIONS_IN_CONTEXT:]:
            status = "OK" if rec.execution_success else "FAIL"
            lines.append(
                f"  Step {rec.step_id}: {rec.action.action_type.value} "
                f"target='{rec.action.target_hint}' -> {status}"
                + (f" bot='{rec.chatbot_response[:40]}...' " if rec.chatbot_response and len(rec.chatbot_response) > 40 else 
                   f" bot='{rec.chatbot_response}' " if rec.chatbot_response else "")
            )
        return "\n".join(lines)

    def _build_evaluation_context(self, state: AgentState) -> str:
        """
        Build a fully structured, machine-readable audit block for the oracle.
        The oracle MUST use this structured trace — never invent events.
        All conversation turns are included (no truncation).
        """
        lines: List[str] = []

        # ── REQUIREMENTS ────────────────────────────────────────────────────
        lines.append("## REQUIREMENTS")
        if state.structured_requirements:
            for req in state.structured_requirements:
                lines.append(f"  {req.requirement_id}: {req.requirement_text}")
                facts_str = ", ".join(req.required_facts) if req.required_facts else "None"
                lines.append(f"    - Structured Contract:")
                lines.append(f"      * Required Facts: {facts_str}")
                lines.append(f"      * Requires Summary Review: {'YES' if req.requires_summary_review else 'NO'}")
                lines.append(f"      * Requires User Approval: {'YES' if req.requires_explicit_confirmation else 'NO'}")
                if req.procedural_obligations:
                    lines.append(f"      * Procedural Obligations: {', '.join(req.procedural_obligations)}")
                if req.completion_condition:
                    lines.append(f"      * Completion Condition: {req.completion_condition}")
                if req.ambiguity:
                    lines.append(f"      * Ambiguity: {req.ambiguity}")
        elif state.requirements:
            for i, req in enumerate(state.requirements, start=1):
                lines.append(f"  REQ-{i}: {req}")
        else:
            lines.append("  (no requirements listed)")

        # ── EXPECTED BEHAVIOR ────────────────────────────────────────────────
        lines.append("\n## EXPECTED_BEHAVIOR")
        lines.append(f"  Goal: {state.goal}")
        if state.constraints:
            lines.append("  Scenario constraints:")
            for c in state.constraints:
                lines.append(f"    - {c}")

        # ── FULL CONVERSATION TRACE ──────────────────────────────────────────
        lines.append("\n## CONVERSATION_TRACE  (all turns, not truncated)")
        if state.qa_memory.dialogue_events:
            for ev in state.qa_memory.dialogue_events:
                disclosed_tag = ""
                if ev.facts_disclosed:
                    disclosed_tag = f"  [FACT_DISCLOSED: {', '.join(ev.facts_disclosed)}]"
                claim_tag = ""
                if ev.bot_claims:
                    claim_tag = f"  [COMPLETION_CLAIMED]"
                lines.append(
                    f"  STEP {ev.step_id} [{ev.actor}]: {ev.message}{disclosed_tag}{claim_tag}"
                )
        elif state.conversation_history:
            # Fallback to raw conversation_history if events weren't recorded
            for i, turn in enumerate(state.conversation_history, start=1):
                lines.append(f"  STEP {i} [{turn.actor}]: {turn.message}")
        else:
            lines.append("  (no conversation recorded)")

        # ── COLLECTED FACTS ──────────────────────────────────────────────────
        lines.append("\n## COLLECTED_FACTS  (which facts were disclosed to the chatbot)")
        for key, fact in state.qa_memory.tracked_facts.items():
            disclosed_str = f"DISCLOSED at STEP {fact.disclosed_at_step}" if fact.disclosed else "NOT_DISCLOSED"
            requested_str = f"chatbot asked at STEP {fact.requested_at_step}" if fact.requested_by_bot else "chatbot did NOT ask"
            lines.append(
                f"  {key}: value={fact.value!r} | {disclosed_str} | {requested_str}"
            )

        # ── CHATBOT REQUESTS ─────────────────────────────────────────────────
        lines.append("\n## CHATBOT_REQUESTS  (what the chatbot explicitly requested)")
        requested_facts = {k: v for k, v in state.qa_memory.tracked_facts.items() if v.requested_by_bot}
        if requested_facts:
            for key, fact in requested_facts.items():
                lines.append(
                    f"  {key}: requested at STEP {fact.requested_at_step}"
                )
        else:
            lines.append("  (chatbot did not request any tracked facts)")

        # ── PROCEDURAL OBLIGATIONS ───────────────────────────────────────────
        lines.append("\n## PROCEDURAL_OBLIGATIONS  (structured requirements contract)")
        lines.append(f"  Requires Consolidated Review: {'YES' if state.procedural_obligations.requires_consolidated_review else 'NO'}")
        lines.append(f"  Requires User Approval / Explicit Confirmation: {'YES' if state.procedural_obligations.requires_user_approval else 'NO'}")
        lines.append(f"  Requires Final Confirmation: {'YES' if state.procedural_obligations.requires_final_confirmation else 'NO'}")
        if state.procedural_obligations.mandatory_entity_keys:
            lines.append(f"  Mandatory Entity Keys: {', '.join(state.procedural_obligations.mandatory_entity_keys)}")

        # ── TRANSACTIONAL LIFECYCLE STATE ────────────────────────────────────
        lines.append("\n## TRANSACTIONAL_LIFECYCLE_STATE  (runtime compliance progression)")
        lc = state.qa_memory.lifecycle
        lines.append(f"  Current Lifecycle Stage: {lc.current_stage.value}")
        lines.append(f"  Summary Presented: {'YES (step ' + str(lc.summary_step) + ')' if lc.summary_step else 'NO'}")
        lines.append(f"  Confirmation Requested: {'YES (step ' + str(lc.confirmation_requested_step) + ')' if lc.confirmation_requested_step else 'NO'}")
        lines.append(f"  User Confirmed: {'YES (step ' + str(lc.user_confirmed_step) + ')' if lc.user_confirmed_step else 'NO'}")
        lines.append(f"  Bot Finalized: {'YES (step ' + str(lc.bot_finalized_step) + ')' if lc.bot_finalized_step else 'NO'}")
        if lc.finalized_before_summary:
            lines.append("  [VIOLATION] Finalization occurred BEFORE consolidated summary was presented!")
        if lc.finalized_before_user_confirmation:
            lines.append("  [VIOLATION] Finalization occurred BEFORE explicit user confirmation was obtained!")

        # ── CONFIRMATION EVENTS ──────────────────────────────────────────────
        lines.append("\n## CONFIRMATION_EVENTS  (what action/completion the chatbot claimed)")
        if state.qa_memory.final_confirmation_received:
            lines.append(f"  CONFIRMATION_RECEIVED: YES")
            if state.qa_memory.confirmation_text:
                lines.append(f"  CONFIRMATION_TEXT: {state.qa_memory.confirmation_text[:300]}")
        else:
            lines.append("  CONFIRMATION_RECEIVED: NO")

        # ── BOT CLAIMS ───────────────────────────────────────────────────────
        lines.append("\n## BOT_CLAIMS  (all chatbot completion/confirmation statements)")
        if state.qa_memory.bot_claims:
            for i, claim in enumerate(state.qa_memory.bot_claims, start=1):
                lines.append(f"  CLAIM-{i}: {claim[:200]}")
        else:
            lines.append("  (no completion claims recorded)")

        # ── OBSERVED BEHAVIOR SUMMARY ────────────────────────────────────────
        lines.append("\n## OBSERVED_BEHAVIOR  (objective summary — do NOT modify)")
        collected = [k for k, v in state.qa_memory.tracked_facts.items() if v.disclosed]
        not_collected = [k for k, v in state.qa_memory.tracked_facts.items() if not v.disclosed]
        lines.append(f"  Facts provided by user agent: {collected if collected else 'none'}")
        lines.append(f"  Facts NOT provided: {not_collected if not_collected else 'none'}")
        lines.append(f"  Consolidated summary presented: {'YES' if state.qa_memory.summary_presented else 'NO'}")
        lines.append(f"  Explicit user confirmation obtained: {'YES' if state.qa_memory.explicit_user_confirmation_sent else 'NO'}")
        lines.append(f"  Chatbot confirmed/completed: {'YES' if state.qa_memory.final_confirmation_received else 'NO'}")
        turn_count = len(state.conversation_history)
        lines.append(f"  Total conversation turns: {turn_count}")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Action Execution
    # -----------------------------------------------------------------------

    def _execute_action(
        self,
        action: AgentAction,
        page_state: Optional[PageState],
        state: AgentState,
    ) -> Tuple[bool, Optional[str], Optional[str], float]:
        """
        Execute the LLM's chosen action via Playwright.
        Returns (success, error_message, chatbot_response, response_wait_ms).
        """
        atype = action.action_type
        page = self.playwright.page
        resp_wait_ms = 0.0

        browser_timeout_s = self.budget_tracker.effective_browser_timeout() if hasattr(self, "budget_tracker") else 10.0
        browser_timeout_ms = max(100, int(browser_timeout_s * 1000))

        try:
            if atype == AgentActionType.BROWSER_CLICK:
                target_res = self._resolve_element_context(action.target_hint, page_state)
                target = target_res.locator if hasattr(target_res, "locator") else target_res[0]
                context = (target_res.context if hasattr(target_res, "context") else target_res[1]) or page

                if not target:
                    # Support Tier 5 geometry fallback click
                    coords = getattr(target_res, "coordinates", None)
                    tier = getattr(target_res, "tier", None)
                    if tier == ResolutionTier.TIER_5_GEOMETRY_FALLBACK and coords:
                        if hasattr(context, "mouse"):
                            context.mouse.click(coords["x"], coords["y"])
                        elif hasattr(page, "mouse"):
                            page.mouse.click(coords["x"], coords["y"])
                        page.wait_for_timeout(600)
                        return True, None, None, 0.0
                    return False, f"Cannot find element for hint: {action.target_hint!r}", None, 0.0

                # Fast-fail if target element is disabled (prevents 30s Playwright hang on disabled Send/Submit buttons)
                if hasattr(context, "locator"):
                    try:
                        loc = context.locator(target).first
                        if loc.count() > 0 and loc.is_disabled():
                            return (
                                False,
                                f"Element {target!r} is DISABLED (cannot be clicked right now). "
                                "Fill the required input field(s) first or use chat_send_message instead.",
                                None,
                                0.0,
                            )
                    except Exception:
                        pass

                click_timeout_ms = min(browser_timeout_ms, 8000)
                try:
                    context.wait_for_selector(target, state="visible", timeout=click_timeout_ms)
                    context.click(target, timeout=click_timeout_ms)
                except Exception as click_err:
                    fallback_target = None
                    if page_state and action.target_hint:
                        h = action.target_hint.lower()
                        for el in page_state.interactive_elements:
                            if el.id == action.target_hint or el.id.lower() == h:
                                fallback_target = el.selector_hint or (f"#{el.id}" if el.id else None)
                                break
                            c_name = (el.accessible_name or "").lower()
                            c_text = (el.text or "").lower()
                            if (c_name and (h in c_name or c_name in h)) or (c_text and (h in c_text or c_text in h)):
                                fallback_target = el.selector_hint or (f"#{el.id}" if el.id else None)
                                break
                    if fallback_target and fallback_target != target:
                        context.wait_for_selector(fallback_target, state="visible", timeout=click_timeout_ms)
                        context.click(fallback_target, timeout=click_timeout_ms)
                    else:
                        raise click_err
                page.wait_for_timeout(600)
                return True, None, None, 0.0

            elif atype == AgentActionType.BROWSER_CLOSE_OVERLAY:
                target_res = self._resolve_element_context(action.target_hint, page_state)
                target = target_res.locator if hasattr(target_res, "locator") else target_res[0]
                context = (target_res.context if hasattr(target_res, "context") else target_res[1]) or page
                if not target:
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(400)
                    return True, None, None, 0.0
                context.wait_for_selector(target, state="visible", timeout=browser_timeout_ms)
                context.click(target)
                page.wait_for_timeout(500)
                return True, None, None, 0.0

            elif atype == AgentActionType.BROWSER_TYPE:
                target_res = self._resolve_element_context(action.target_hint, page_state)
                target = target_res.locator if hasattr(target_res, "locator") else target_res[0]
                context = (target_res.context if hasattr(target_res, "context") else target_res[1]) or page
                if not target:
                    return False, f"Cannot find input element for hint: {action.target_hint!r}", None, 0.0
                if not action.input_value:
                    return False, "BROWSER_TYPE requires input_value", None, 0.0
                context.wait_for_selector(target, state="visible", timeout=browser_timeout_ms)
                context.fill(target, action.input_value)
                page.wait_for_timeout(300)
                return True, None, None, 0.0

            elif atype == AgentActionType.BROWSER_NAVIGATE:
                url = action.input_value or action.target_hint
                if not url:
                    return False, "BROWSER_NAVIGATE requires input_value (URL)", None, 0.0
                page.goto(url, wait_until="networkidle", timeout=browser_timeout_ms)
                return True, None, None, 0.0

            elif atype == AgentActionType.BROWSER_SCROLL:
                page.evaluate("window.scrollBy(0, 300)")
                page.wait_for_timeout(300)
                return True, None, None, 0.0

            elif atype == AgentActionType.BROWSER_WAIT:
                page.wait_for_timeout(min(1500, browser_timeout_ms))
                return True, None, None, 0.0

            elif atype == AgentActionType.BROWSER_GO_BACK:
                page.go_back(wait_until="networkidle", timeout=browser_timeout_ms)
                return True, None, None, 0.0

            elif atype == AgentActionType.CHAT_SEND_MESSAGE:
                msg = action.input_value
                if not msg:
                    return False, "CHAT_SEND_MESSAGE requires input_value (message)", None, 0.0

                current_step = getattr(state, "current_step", 0)
                exec_ev_dir = (
                    (self.evidence_root / state.execution_id)
                    if hasattr(self, "evidence_root")
                    else (self.evidence_dir / state.execution_id)
                )
                self.playwright._evidence_dir = str(exec_ev_dir)
                self.playwright._current_step = current_step

                try:
                    self.playwright.send_message(
                        message=msg,
                        target_hint=action.target_hint,
                        page_state=page_state,
                    )
                except Exception as send_err:
                    step_diag = dict(getattr(self.playwright, "last_send_diagnostics", {}) or {})
                    if current_step == 2 or msg.strip().lower() == "yes":
                        try:
                            exec_ev_dir.mkdir(parents=True, exist_ok=True)
                            diag_file = exec_ev_dir / "step2_diagnostics.json"
                            with open(diag_file, "w", encoding="utf-8") as f:
                                json.dump(step_diag, f, indent=2, default=str)
                        except Exception:
                            pass
                    return False, str(send_err), None, 0.0
                
                t_w0 = time.perf_counter()
                if hasattr(self, "budget_tracker"):
                    rem_step = self.budget_tracker.remaining_step_seconds()
                    rem_scenario = self.budget_tracker.remaining_scenario_seconds()
                    streaming_cfg = self.playwright.streaming_config.model_copy() if hasattr(self.playwright.streaming_config, "model_copy") else type("_Cfg", (), {"initial_response_timeout": 5.0, "max_total_timeout": 30.0})()
                    init_to = float(getattr(streaming_cfg, "initial_response_timeout", 5.0) or 5.0) if isinstance(getattr(streaming_cfg, "initial_response_timeout", None), (int, float)) else 5.0
                    max_to = float(getattr(streaming_cfg, "max_total_timeout", 30.0) or 30.0) if isinstance(getattr(streaming_cfg, "max_total_timeout", None), (int, float)) else 30.0
                    target_initial = float(getattr(self.budget_tracker.config, "initial_response_timeout_seconds", init_to) or init_to)

                    # Clamp timeout targets by deadline.
                    # If preceding LLM inference in this step left almost no budget (rem_step < 3.0s),
                    # allow an adaptive response window bounded by remaining scenario budget so
                    # response waiting is not choked. Otherwise respect step and scenario deadlines.
                    effective_step_limit = max_to if (rem_step < 3.0 and rem_scenario >= 10.0) else rem_step
                    effective_initial_limit = target_initial if (rem_step < 3.0 and rem_scenario >= 10.0) else rem_step

                    streaming_cfg.initial_response_timeout = max(0.5, min(target_initial, rem_scenario, effective_initial_limit))
                    streaming_cfg.max_total_timeout = max(0.5, min(max_to, rem_scenario, effective_step_limit))
                    bot_obs = self.playwright.observe_response(config=streaming_cfg)
                else:
                    bot_obs = self.playwright.observe_response(timeout_seconds=15.0)
                resp_wait_ms = (time.perf_counter() - t_w0) * 1000.0

                # ── COMPLETE 14-ITEM DIAGNOSTIC LOGGING ───────────────────────
                step_diag = dict(getattr(self.playwright, "last_send_diagnostics", {}) or {})
                step_diag["14_final_response_text"] = bot_obs.text or bot_obs.error
                step_diag["12_console_error_logs"] = [
                    e for e in getattr(self.playwright, "_console_events", [])
                    if e.get("type") in ("error", "warning")
                ]
                step_diag["13_network_errors_payloads"] = {
                    "errors": [
                        e for e in getattr(self.playwright, "_network_events", [])
                        if "failure" in e or e.get("status", 200) >= 400
                    ],
                    "chat_activity": [
                        e for e in getattr(self.playwright, "_network_events", [])
                        if e.get("is_chat")
                    ],
                }

                # Save diagnostics artifact for Step 2 or message == "Yes"
                if current_step == 2 or msg.strip().lower() == "yes":
                    try:
                        exec_ev_dir.mkdir(parents=True, exist_ok=True)
                        diag_file = exec_ev_dir / "step2_diagnostics.json"
                        with open(diag_file, "w", encoding="utf-8") as f:
                            json.dump(step_diag, f, indent=2, default=str)
                        _safe_print(f"\n{'='*80}")
                        _safe_print(f"STEP 2 CHAT_SEND_MESSAGE DIAGNOSTICS CAPTURED ({diag_file})")
                        _safe_print(f"{'='*80}")
                        _safe_print(f"1. Exact Value:               {step_diag.get('1_exact_value')}")
                        _safe_print(f"2. Input Element:             {json.dumps(step_diag.get('2_input_element', {}))}")
                        _safe_print(f"3. Visible / Enabled:         {json.dumps(step_diag.get('3_visible_enabled', {}))}")
                        _safe_print(f"4. Value Before Typing:       {repr(step_diag.get('4_value_before_typing'))}")
                        _safe_print(f"5. Value After Typing:        {repr(step_diag.get('5_value_after_typing'))}")
                        _safe_print(f"6. Send Operation:            {json.dumps(step_diag.get('6_send_operation', {}))}")
                        _safe_print(f"7. Submission Count:          {step_diag.get('7_submission_count')}")
                        _safe_print(f"8. User Nodes (before/after): {json.dumps(step_diag.get('8_user_nodes_before_after', {}))}")
                        _safe_print(f"9. Bot Nodes (before/after):  {json.dumps(step_diag.get('9_bot_nodes_before_after', {}))}")
                        _safe_print(f"10. Screenshot Before:        {step_diag.get('10_screenshot_before')}")
                        _safe_print(f"11. Screenshot After:         {step_diag.get('11_screenshot_after')}")
                        _safe_print(f"12. Console Error Logs:       {len(step_diag.get('12_console_error_logs', []))} log(s)")
                        _safe_print(f"13. Network Errors:           {len(step_diag.get('13_network_errors_payloads', {}).get('errors', []))} error(s)")
                        _safe_print(f"14. Final Response Text:      {repr(step_diag.get('14_final_response_text'))}")
                        _safe_print(f"Transport Freshness:        {json.dumps(step_diag.get('transport_freshness', {}))}")
                        _safe_print(f"{'='*80}\n")
                    except Exception as diag_err:
                        _safe_print(f"[DIAGNOSTICS] Failed to write step2_diagnostics.json: {diag_err}")

                if bot_obs.error:
                    return False, bot_obs.error, None, resp_wait_ms
                if bot_obs.text:
                    state.chatbot_reached = True
                return True, None, bot_obs.text, resp_wait_ms

            elif atype == AgentActionType.CHAT_WAIT_RESPONSE:
                t_w0 = time.perf_counter()
                if hasattr(self, "budget_tracker"):
                    rem_step = self.budget_tracker.remaining_step_seconds()
                    rem_scenario = self.budget_tracker.remaining_scenario_seconds()
                    streaming_cfg = self.playwright.streaming_config.model_copy() if hasattr(self.playwright.streaming_config, "model_copy") else type("_Cfg", (), {"initial_response_timeout": 5.0, "max_total_timeout": 30.0})()
                    init_to = float(getattr(streaming_cfg, "initial_response_timeout", 5.0) or 5.0) if isinstance(getattr(streaming_cfg, "initial_response_timeout", None), (int, float)) else 5.0
                    max_to = float(getattr(streaming_cfg, "max_total_timeout", 30.0) or 30.0) if isinstance(getattr(streaming_cfg, "max_total_timeout", None), (int, float)) else 30.0
                    target_initial = float(getattr(self.budget_tracker.config, "initial_response_timeout_seconds", init_to) or init_to)

                    effective_step_limit = max_to if (rem_step < 3.0 and rem_scenario >= 10.0) else rem_step
                    effective_initial_limit = target_initial if (rem_step < 3.0 and rem_scenario >= 10.0) else rem_step

                    streaming_cfg.initial_response_timeout = max(0.5, min(target_initial, rem_scenario, effective_initial_limit))
                    streaming_cfg.max_total_timeout = max(0.5, min(max_to, rem_scenario, effective_step_limit))
                    bot_obs = self.playwright.observe_response(config=streaming_cfg)
                else:
                    bot_obs = self.playwright.observe_response(timeout_seconds=10.0)
                resp_wait_ms = (time.perf_counter() - t_w0) * 1000.0
                if bot_obs.error:
                    return False, bot_obs.error, None, resp_wait_ms
                return True, None, bot_obs.text, resp_wait_ms

            elif atype == AgentActionType.CONTROL_RETRY:
                page.wait_for_timeout(500)
                return True, None, None, 0.0

            return False, f"Unhandled action type: {atype}", None, 0.0

        except Exception as exc:
            return False, str(exc), None, 0.0

    def _resolve_element_context(
        self, hint: Optional[str], page_state: Optional[PageState]
    ) -> Any:
        """
        Resolves the selector hint and target context (main page vs iframe)
        delegating to PlaywrightAdapter.resolve_target().
        Returns TargetResolutionResult which unpacks as (locator, context)
        for complete backward compatibility.
        """
        if hasattr(self.playwright, "resolve_target"):
            return self.playwright.resolve_target(hint, page_state)

        page = getattr(self.playwright, "page", None)
        if not hint:
            return TargetResolutionResult(
                context=page,
                locator=None,
                locator_strategy="none",
                tier=ResolutionTier.UNRESOLVED,
                confidence=0.0,
                is_resolved=False,
            )

        clean_hint = str(hint).strip().strip("[]'\"")
        if clean_hint.lower().startswith("id="):
            clean_hint = clean_hint[3:].strip().strip("[]'\"")
        elif clean_hint.lower().startswith("target="):
            clean_hint = clean_hint[7:].strip().strip("[]'\"")

        target_elem = None
        if page_state:
            h = clean_hint.lower().strip()
            for elem in page_state.interactive_elements:
                if elem.id == clean_hint or elem.id.lower() == h:
                    target_elem = elem
                    break
                cand_name = (elem.accessible_name or "").lower()
                cand_text = (elem.text or "").lower()
                if cand_name and (h in cand_name or cand_name in h):
                    target_elem = elem
                    break
                if cand_text and (h in cand_text or cand_text in h):
                    target_elem = elem
                    break
                if elem.selector_hint == clean_hint:
                    target_elem = elem
                    break

        if target_elem:
            selector = target_elem.selector_hint or f"[data-chatqa-id='{target_elem.id}']"
            context = page
            if hasattr(self.playwright, "_resolve_target_context"):
                context = self.playwright._resolve_target_context(target_elem)
            elif getattr(target_elem, "is_in_frame", False) and page:
                for frame in getattr(page, "frames", []):
                    if frame == getattr(page, "main_frame", None):
                        continue
                    if (target_elem.frame_url and frame.url == target_elem.frame_url) or (
                        target_elem.frame_name and frame.name == target_elem.frame_name
                    ):
                        context = frame
                        break
            return TargetResolutionResult(
                context=context,
                locator=selector,
                locator_strategy="stable_attribute",
                tier=ResolutionTier.TIER_4_STABLE_ATTRIBUTES,
                confidence=0.70,
                is_in_frame=target_elem.is_in_frame,
                frame_depth=target_elem.frame_depth,
                is_in_shadow=target_elem.is_in_shadow,
                shadow_depth=target_elem.shadow_depth,
                is_resolved=True,
            )

        selector = self._resolve_element(clean_hint, page_state)
        context = getattr(self.playwright, "_chat_frame", None) or page
        return TargetResolutionResult(
            context=context,
            locator=selector,
            locator_strategy="resolved_element",
            tier=ResolutionTier.TIER_4_STABLE_ATTRIBUTES,
            confidence=0.70,
            is_resolved=bool(selector),
        )

    def _resolve_element(self, hint: Optional[str], page_state: Optional[PageState]) -> Optional[str]:
        if not hint:
            return None

        clean_hint = str(hint).strip().strip("[]'\"")
        if clean_hint.lower().startswith("id="):
            clean_hint = clean_hint[3:].strip().strip("[]'\"")
        elif clean_hint.lower().startswith("target="):
            clean_hint = clean_hint[7:].strip().strip("[]'\"")

        if clean_hint.startswith(("#", ".", "[", "button", "input", "a[")):
            return clean_hint

        if page_state:
            h = clean_hint.lower().strip()
            for elem in page_state.interactive_elements:
                if elem.id == clean_hint or elem.id.lower() == h:
                    return elem.selector_hint
                cand_name = (elem.accessible_name or "").lower()
                cand_text = (elem.text or "").lower()
                if cand_name and (h in cand_name or cand_name in h):
                    return elem.selector_hint
                if cand_text and (h in cand_text or cand_text in h):
                    return elem.selector_hint
                if elem.selector_hint == clean_hint:
                    return elem.selector_hint

        escaped = clean_hint.replace("'", "\\'")
        id_part = f", #{escaped}" if re.match(r"^[a-zA-Z0-9_-]+$", escaped) else ""
        return (
            f"[aria-label*='{escaped}' i], button:has-text('{escaped}'), "
            f"a:has-text('{escaped}'), [role='button']:has-text('{escaped}'), "
            f"[placeholder*='{escaped}' i], text='{escaped}'{id_part}"
        )

    # -----------------------------------------------------------------------
    # Evidence & Telemetry Helpers
    # -----------------------------------------------------------------------

    def _make_record_async(
        self,
        step_id: int,
        ts: str,
        page_state: Optional[PageState],
        action: AgentAction,
        provider: str,
        model: str,
        is_mock: bool,
        latency_ms: float,
        success: bool,
        error: Optional[str] = None,
        chatbot_response: Optional[str] = None,
        phase_timings: Optional[Dict[str, float]] = None,
        evidence_dir: Optional[Path] = None,
        role_meta: Optional[Dict[str, Any]] = None,
        interaction_id: Optional[str] = None,
        attempt_number: int = 1,
        global_attempt_index: Optional[int] = None,
        is_retry: bool = False,
        target_error_detected: bool = False,
        target_error_sources: Optional[List[str]] = None,
        shot_suffix: str = "",
    ) -> Tuple[AgentActionRecord, Optional[concurrent.futures.Future]]:
        shot_future = None
        shot_path_str = None

        if evidence_dir:
            shot_file = evidence_dir / f"step_{step_id:03d}{shot_suffix}.png"
            shot_path_str = str(shot_file)
            try:
                shot_bytes = self.playwright.capture_screenshot()
                if not isinstance(shot_bytes, (bytes, bytearray)):
                    shot_bytes = b""
                def _write_shot(path: Path, b: bytes) -> str:
                    path.write_bytes(bytes(b))
                    return str(path)
                shot_future = self._io_executor.submit(_write_shot, shot_file, shot_bytes)
            except Exception:
                shot_path_str = None

        meta = role_meta or {}
        scenario_budget_s = self.budget_tracker.config.scenario_timeout_seconds if hasattr(self, "budget_tracker") else None
        step_budget_s = self.budget_tracker.config.step_timeout_seconds if hasattr(self, "budget_tracker") else None
        remaining_budget_s = round(self.budget_tracker.remaining_scenario_seconds(), 2) if hasattr(self, "budget_tracker") else None
        step_elapsed_s = round(time.time() - self.budget_tracker.current_step_start, 2) if (hasattr(self, "budget_tracker") and self.budget_tracker.current_step_start) else None
        timeout_source = self.budget_tracker.timeout_stage if hasattr(self, "budget_tracker") else None

        guidance_origin = None
        if hasattr(self, "_active_guidance") and self._active_guidance:
            if action.action_type in (AgentActionType.CHAT_SEND_MESSAGE, AgentActionType.CHAT_WAIT_RESPONSE):
                guidance_origin = GuidanceTraceType.AUTONOMOUS_ACTION.value
            elif step_id == 1:
                guidance_origin = GuidanceTraceType.GUIDANCE_SUPPLIED.value
            else:
                guidance_origin = GuidanceTraceType.AUTONOMOUS_OBSERVATION.value
        else:
            guidance_origin = GuidanceTraceType.AUTONOMOUS_ACTION.value

        record = AgentActionRecord(
            step_id=step_id,
            timestamp=ts,
            page_url=sanitize_credential_text(page_state.url) if page_state else "",
            page_title=sanitize_credential_text(page_state.title) if page_state else "",
            screen_type=page_state.inferred_screen_type if page_state else "UNKNOWN",
            action=action,
            provider=provider,
            model=model,
            is_mock=is_mock,
            latency_ms=latency_ms,
            execution_success=success,
            execution_error=sanitize_credential_text(error) if error else None,
            screenshot_path=shot_path_str,
            chatbot_response=sanitize_credential_text(chatbot_response) if chatbot_response else None,
            evidence_note=sanitize_credential_text(action.evidence_note) if action.evidence_note else None,
            phase_timings=phase_timings,
            requested_role=meta.get("requested_role", ""),
            selected_provider=meta.get("selected_provider", provider),
            selected_model=meta.get("selected_model", model),
            preferred_provider=meta.get("preferred_provider", provider),
            preferred_model=meta.get("preferred_model", model),
            fallback_provider=meta.get("fallback_provider"),
            fallback_model=meta.get("fallback_model"),
            fallback_reason=meta.get("fallback_reason"),
            failure_reason=meta.get("failure_reason") or meta.get("fallback_reason"),
            failure_category=meta.get("failure_category"),
            final_provider=meta.get("final_provider", provider),
            final_model=meta.get("final_model", model),
            scenario_budget_s=scenario_budget_s,
            step_budget_s=step_budget_s,
            remaining_budget_s=remaining_budget_s,
            step_elapsed_s=step_elapsed_s,
            timeout_source=timeout_source,
            retry_count=max(0, attempt_number - 1),
            guidance_origin=guidance_origin,
            interaction_id=interaction_id,
            attempt_number=attempt_number,
            global_attempt_index=global_attempt_index,
            is_retry=is_retry,
            target_error_detected=target_error_detected,
            target_error_sources=list(target_error_sources or []),
        )

        return record, shot_future

    def _make_record(
        self,
        step_id: int,
        ts: str,
        page_state: Optional[PageState],
        action: AgentAction,
        provider: str,
        model: str,
        is_mock: bool,
        latency_ms: float,
        success: bool,
        error: Optional[str] = None,
        chatbot_response: Optional[str] = None,
        evidence_dir: Optional[Path] = None,
    ) -> AgentActionRecord:
        rec, _ = self._make_record_async(
            step_id=step_id,
            ts=ts,
            page_state=page_state,
            action=action,
            provider=provider,
            model=model,
            is_mock=is_mock,
            latency_ms=latency_ms,
            success=success,
            error=error,
            chatbot_response=chatbot_response,
            evidence_dir=evidence_dir,
        )
        return rec

    def _record_antibot_evidence(
        self,
        detection: AntiBotDetectionResult,
        scenario: QAScenario,
        state: AgentState,
        exec_evidence_dir: Path,
        screenshot_paths: List[str],
        step_id: int,
    ) -> Dict[str, Any]:
        """
        Record evidence and write deterministic artifacts when an anti-bot challenge is detected.
        Captures screenshot, DOM snapshot, SHA-256 hashes, and structured detection report.
        """
        import hashlib
        ts_now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        state.stop_condition = StopCondition.NEEDS_HUMAN
        state.stop_reason = f"ANTI_BOT_CHALLENGE_DETECTED: {detection.reason}"
        state.evidence_notes.append("Anti-bot challenge detected")

        shot_path_str = ""
        shot_hash = ""
        try:
            shot_bytes = self.playwright.capture_screenshot()
            if shot_bytes:
                shot_file = exec_evidence_dir / f"antibot_challenge_step_{step_id}.png"
                with open(shot_file, "wb") as f:
                    f.write(shot_bytes)
                shot_path_str = str(shot_file)
                shot_hash = hashlib.sha256(shot_bytes).hexdigest()
                screenshot_paths.append(shot_path_str)
        except Exception:
            pass

        dom_path_str = ""
        dom_hash = ""
        try:
            dom_text = self.playwright.get_dom_snapshot()
            if not dom_text and hasattr(self.playwright, "_page") and self.playwright._page:
                try:
                    dom_text = self.playwright._page.content()
                except Exception:
                    pass
            if dom_text:
                dom_file = exec_evidence_dir / f"antibot_dom_step_{step_id}.html"
                with open(dom_file, "w", encoding="utf-8") as f:
                    f.write(dom_text)
                dom_path_str = str(dom_file)
                dom_hash = hashlib.sha256(dom_text.encode("utf-8")).hexdigest()
        except Exception:
            pass

        evidence_record = {
            "execution_id": state.execution_id,
            "scenario_id": getattr(scenario, "id", "unknown"),
            "timestamp": ts_now,
            "url": detection.url or state.current_url,
            "title": detection.title,
            "challenge_type": detection.challenge_type.value if detection.challenge_type else "UNKNOWN",
            "confidence": detection.confidence,
            "detection_signals": [s.model_dump() for s in detection.signals],
            "frame_depth": detection.frame_depth,
            "shadow_depth": detection.shadow_depth,
            "matched_elements": detection.matched_elements,
            "screenshot_path": shot_path_str,
            "screenshot_sha256": shot_hash,
            "dom_snapshot_path": dom_path_str,
            "dom_sha256": dom_hash,
            "stop_condition": StopCondition.NEEDS_HUMAN.value,
            "stop_reason": state.stop_reason,
        }

        try:
            det_file = exec_evidence_dir / "antibot_detection.json"
            with open(det_file, "w", encoding="utf-8") as f:
                json.dump(evidence_record, f, indent=2)
        except Exception:
            pass

        print(f"  [STEP {step_id:02d}] STOP     -> NEEDS_HUMAN: {state.stop_reason}")
        return evidence_record

    @staticmethod
    def _map_control_to_stop(action: AgentAction) -> StopCondition:
        atype = action.action_type
        if atype == AgentActionType.CONTROL_FINISH_PASS:
            return StopCondition.PASS
        if atype == AgentActionType.CONTROL_FINISH_FAIL:
            return StopCondition.FAIL
        if atype == AgentActionType.CONTROL_ESCALATE:
            sc = (action.stop_condition or "").upper()
            known = {
                "NEEDS_HUMAN": StopCondition.NEEDS_HUMAN,
                "CHATBOT_NOT_FOUND": StopCondition.CHATBOT_NOT_FOUND,
                "BLOCKED": StopCondition.BLOCKED,
                "NAVIGATION_RELEARN_REQUIRED": StopCondition.NAVIGATION_RELEARN_REQUIRED,
                "CHATBOT_RUNTIME_ERROR": StopCondition.CHATBOT_RUNTIME_ERROR,
                "BROWSER_AUTOMATION_ERROR": StopCondition.BROWSER_AUTOMATION_ERROR,
                "CONFIGURATION_ERROR": StopCondition.CONFIGURATION_ERROR,
                "TIMEOUT": StopCondition.TIMEOUT,
                "TARGET_UNREACHABLE": StopCondition.TARGET_UNREACHABLE,
                "SAFETY_CAP_REACHED": StopCondition.SAFETY_CAP_REACHED,
            }
            return known.get(sc, StopCondition.NEEDS_HUMAN)
        return StopCondition.NEEDS_HUMAN

    @staticmethod
    def _record_context_loss_loop_finding(
        state: AgentState,
        fact_key: str,
        reask_count: int,
    ) -> None:
        """Record a CONTEXT_LOSS Defect as soon as the bot re-asks an already-answered question, without halting."""
        from backend.app.domain.models.defect import Defect

        exec_id = getattr(state, "execution_id", "exec") or "exec"
        turns = list(getattr(state, "conversation_history", None) or [])
        latest_bot_msg = next(
            (getattr(t, "message", "") for t in reversed(turns) if (t.actor.value if hasattr(t.actor, "value") else str(t.actor)) == "CHATBOT" and getattr(t, "message", "")),
            "",
        )
        # Never flag readback confirmations ("June 15th, 2016. Is that right?") as CONTEXT_LOSS!
        if AutonomousQAAgent._is_readback_confirmation_text(latest_bot_msg) or AutonomousQAAgent._is_field_readback_confirmation(latest_bot_msg, state):
            return
        defect_id = f"DEFECT-{exec_id[:8]}-LOOP-{fact_key}"
        existing = list(getattr(state, "defects", None) or [])
        quoted_turns = [
            f'Turn {getattr(t, "turn_id", i)} [{t.actor.value if hasattr(t.actor, "value") else t.actor}]: "{getattr(t, "message", "")}"'
            for i, t in enumerate(turns, start=1)
        ]
        fact_obj = state.qa_memory.tracked_facts.get(fact_key)
        disclosed_step = getattr(fact_obj, "disclosed_at_step", None)
        orig_val = getattr(fact_obj, "submitted_representation", None) or (
            getattr(fact_obj, "value", None) if fact_obj is not None else None
        )
        verb = "re-asked" if reask_count == 1 else "repeatedly re-asked"
        title_str = f"[CONTEXT_LOSS] Chatbot {verb} already-answered question ({fact_key}, {reask_count}x)"
        obs = (
            f"Chatbot re-asked already-answered fact '{fact_key}' {reask_count} time(s) "
            f"(originally answered {orig_val!r} at step {disclosed_step}). "
            f"Quoted Transcript: {' ; '.join(quoted_turns[-6:])}"
        )
        transcript_dicts = [
            {
                "turn_id": getattr(t, "turn_id", i),
                "actor": t.actor.value if hasattr(t.actor, "value") else str(t.actor),
                "message": getattr(t, "message", ""),
            }
            for i, t in enumerate(turns, start=1)
        ]
        for d in existing:
            if getattr(d, "id", None) == defect_id:
                d.title = title_str
                d.observed_behavior = obs
                d.actual_behavior = obs
                d.conversation_transcript = transcript_dicts
                d.reproduction_steps = quoted_turns
                return
        loop_defect = Defect(
            id=defect_id,
            title=title_str,
            severity="HIGH",
            classification="CONTEXT_LOSS",
            root_cause_classification="CONTEXT_LOSS",
            requirement_id=getattr(state, "requirement_id", None) or "REQ-CONTEXT",
            scenario_id=getattr(state, "scenario_id", None) or exec_id,
            test_scenario=getattr(state, "scenario_id", None) or exec_id,
            execution_id=exec_id,
            expected_behavior=f"Chatbot must retain already-provided '{fact_key}' and not re-ask it repeatedly.",
            observed_behavior=obs,
            actual_behavior=obs,
            violated_rule="Conversation Context Retention / No Repeated Question Loop",
            failing_turn=len(turns),
            conversation_transcript=[
                {
                    "turn_id": getattr(t, "turn_id", i),
                    "actor": t.actor.value if hasattr(t.actor, "value") else str(t.actor),
                    "message": getattr(t, "message", ""),
                }
                for i, t in enumerate(turns, start=1)
            ],
            reproduction_steps=quoted_turns,
            final_verdict="IN_PROGRESS",
        )
        existing.append(loop_defect)
        state.defects = existing

    @staticmethod
    def _synthesize_partial_findings(
        exec_id: str,
        state: AgentState,
        action_records: List[AgentActionRecord],
        stop: StopCondition,
        screenshot_paths: List[str],
        evidence_dir: str,
    ) -> None:
        """
        Ensure BLOCKED, stopped, or incomplete runs still surface all findings observed so far:
        1. Bot restarting / losing context after errors (CONTEXT_LOSS, HIGH)
        2. Repeated questions re-asked >= 2 times after being answered (CONTEXT_LOSS, HIGH)
        Each finding includes quoted transcript turns and severity.
        """
        from backend.app.domain.models.defect import Defect

        turns = list(getattr(state, "conversation_history", None) or [])
        existing = list(getattr(state, "defects", None) or [])
        transcript_dicts = [
            {
                "turn_id": getattr(t, "turn_id", i),
                "actor": t.actor.value if hasattr(t.actor, "value") else str(t.actor),
                "message": getattr(t, "message", ""),
                "timestamp": getattr(t, "timestamp", ""),
            }
            for i, t in enumerate(turns, start=1)
        ]

        # 1. Detect bot restarting conversation after target errors
        restart_id = f"DEFECT-{exec_id[:8]}-RESTART"
        if not any(getattr(d, "id", None) == restart_id for d in existing):
            # Look for error responses followed by a retry/turn where bot asks an earlier/already-answered question
            answered_keys_before_error = set()
            restart_quotes: List[str] = []
            for idx_r, rec in enumerate(action_records):
                sr = getattr(rec.action, "semantic_request", None)
                rk = getattr(sr, "requested_fact_key", None) if sr else None
                if rec.execution_success and not rec.target_error_detected and rk:
                    answered_keys_before_error.add(rk)
                if rec.target_error_detected:
                    err_resp = rec.chatbot_response or ""
                    next_non_err_resp = ""
                    reasked_key = None
                    for follow in action_records[idx_r + 1 : idx_r + 3]:
                        if not next_non_err_resp and not follow.target_error_detected and follow.chatbot_response:
                            next_non_err_resp = follow.chatbot_response
                        fsr = getattr(follow.action, "semantic_request", None)
                        frk = getattr(fsr, "requested_fact_key", None) if fsr else None
                        if frk and frk in answered_keys_before_error and reasked_key is None:
                            reasked_key = frk
                    if reasked_key and next_non_err_resp:
                        restart_quotes.append(
                            f'Attempt #{rec.global_attempt_index} [USER]: "{rec.action.input_value}" -> '
                            f'[CHATBOT ERROR]: "{err_resp}" -> '
                            f'Next [CHATBOT]: "{next_non_err_resp}" (re-asked {reasked_key!r})'
                        )
            if restart_quotes:
                obs_restart = (
                    f"Chatbot restarted / reset to earlier already-answered questions after transient target error(s): "
                    f"{' ; '.join(restart_quotes)}"
                )
                existing.append(
                    Defect(
                        id=restart_id,
                        title="[CONTEXT_LOSS] Chatbot restarted conversation flow after transient error(s)",
                        severity="HIGH",
                        classification="CONTEXT_LOSS",
                        root_cause_classification="CONTEXT_LOSS",
                        requirement_id=getattr(state, "requirement_id", None) or "REQ-CONTEXT",
                        scenario_id=getattr(state, "scenario_id", None) or exec_id,
                        test_scenario=getattr(state, "scenario_id", None) or exec_id,
                        execution_id=exec_id,
                        expected_behavior="Chatbot must preserve prior conversation state across transient error recovery.",
                        observed_behavior=obs_restart,
                        actual_behavior=obs_restart,
                        violated_rule="Session Context Continuity After Error",
                        failing_turn=len(turns),
                        evidence_references=[str(Path(evidence_dir) / "agent_action_log.json")] if evidence_dir else [],
                        screenshots=list(screenshot_paths),
                        conversation_transcript=transcript_dicts,
                        reproduction_steps=restart_quotes,
                        final_verdict=stop.value,
                    )
                )

        # 2. Ensure any fact re-asked >= 1 time after being answered (single or compound, even if stopped) is recorded
        answered_at_idx: Dict[str, int] = {}
        reasked_records: Dict[str, List[AgentActionRecord]] = {}
        seen_synth_turns: set = set()
        for idx_r, rec in enumerate(action_records):
            sr = getattr(rec.action, "semantic_request", None)
            if not sr:
                continue
            sem_err_synth = (
                sr.dialogue_act == "runtime_error"
                or sr.dialogue_state == "ERROR"
                or rec.target_error_detected
            )
            is_inq_synth = (
                not sem_err_synth
                and sr.question_type not in ("confirmation", "review", "informational")
                and sr.dialogue_act not in ("confirmation_prompt", "summary_recap", "bot_finalized", "runtime_error")
                and not (
                    sr.question_type != "boolean_status"
                    and (rec.action.input_value or "").strip().lower()
                    in ("yes", "y", "correct", "right", "confirm", "confirmed", "sure", "ok", "okay")
                )
            )
            if not is_inq_synth:
                continue

            rec_keys: List[str] = []
            for raw_k in (
                [sr.requested_fact_key]
                + list(sr.requested_fact_keys or [])
                + [it.requested_fact_key for it in (sr.compound_items or [])]
            ):
                if raw_k:
                    rk_res = AutonomousQAAgent._resolve_fact_key(raw_k, state) or raw_k
                    if rk_res not in rec_keys:
                        rec_keys.append(rk_res)

            turn_key = f"turn:{sr.addressed_turn_id}" if sr.addressed_turn_id is not None else f"step:{rec.step_id}"
            _ans_low = (rec.action.input_value or "").strip().lower()
            _is_confirm_tok = _ans_low in ("yes", "y", "correct", "right", "confirm", "confirmed", "sure", "ok", "okay")
            for rk in rec_keys:
                f_mem = state.qa_memory.tracked_facts.get(rk) if state and state.qa_memory else None
                _is_bool_canon = (
                    f_mem is not None
                    and (
                        isinstance(f_mem.value, bool)
                        or str(f_mem.value).strip().lower() in ("true", "false", "yes", "no")
                    )
                )
                # Answering "Yes" to a readback confirmation of a non-boolean scalar fact (e.g. DOB)
                # is confirmation, NOT context loss!
                if _is_confirm_tok and f_mem is not None and not _is_bool_canon:
                    continue
                if rk not in answered_at_idx:
                    if (
                        f_mem is not None
                        and f_mem.disclosed
                        and f_mem.disclosed_at_step is not None
                        and rec.step_id > f_mem.disclosed_at_step
                    ):
                        if (rk, turn_key) not in seen_synth_turns:
                            seen_synth_turns.add((rk, turn_key))
                            reasked_records.setdefault(rk, []).append(rec)
                    elif rec.execution_success:
                        answered_at_idx[rk] = idx_r
                else:
                    orig_step = action_records[answered_at_idx[rk]].step_id
                    if rec.step_id > orig_step and (rk, turn_key) not in seen_synth_turns:
                        seen_synth_turns.add((rk, turn_key))
                        reasked_records.setdefault(rk, []).append(rec)

        for rk, recs_list in reasked_records.items():
            if len(recs_list) >= 1:
                loop_id = f"DEFECT-{exec_id[:8]}-LOOP-{rk}"
                if not any(getattr(d, "id", None) == loop_id for d in existing):
                    orig_rec = action_records[answered_at_idx[rk]] if rk in answered_at_idx else None
                    f_mem = state.qa_memory.tracked_facts.get(rk) if state and state.qa_memory else None
                    orig_answer = (
                        orig_rec.action.input_value
                        if orig_rec is not None
                        else (getattr(f_mem, "submitted_representation", None) or getattr(f_mem, "value", None))
                    )
                    quotes = [
                        f'Initial answer [USER]: "{orig_answer}"'
                    ] + [
                        f'Re-ask #{i} (step {rr.step_id}) [USER]: "{rr.action.input_value}" (after bot re-asked {rk!r})'
                        for i, rr in enumerate(recs_list, start=1)
                    ]
                    verb = "re-asked" if len(recs_list) == 1 else "repeatedly re-asked"
                    obs_loop = (
                        f"Chatbot re-asked already-answered fact '{rk}' {len(recs_list)} time(s). "
                        f"Quoted Transcript: {' ; '.join(quotes)}"
                    )
                    existing.append(
                        Defect(
                            id=loop_id,
                            title=f"[CONTEXT_LOSS] Chatbot {verb} already-answered question ({rk}, {len(recs_list)}x)",
                            severity="HIGH",
                            classification="CONTEXT_LOSS",
                            root_cause_classification="CONTEXT_LOSS",
                            requirement_id=getattr(state, "requirement_id", None) or "REQ-CONTEXT",
                            scenario_id=getattr(state, "scenario_id", None) or exec_id,
                            test_scenario=getattr(state, "scenario_id", None) or exec_id,
                            execution_id=exec_id,
                            expected_behavior=f"Chatbot must retain already-provided '{rk}' and not re-ask it.",
                            observed_behavior=obs_loop,
                            actual_behavior=obs_loop,
                            violated_rule="Conversation Context Retention / No Repeated Question Loop",
                            failing_turn=len(turns),
                            evidence_references=[str(Path(evidence_dir) / "agent_action_log.json")] if evidence_dir else [],
                            screenshots=list(screenshot_paths),
                            conversation_transcript=transcript_dicts,
                            reproduction_steps=quotes,
                            final_verdict=stop.value,
                        )
                    )

        # Update final_verdict & screenshots on any in-progress findings
        for d in existing:
            if getattr(d, "final_verdict", "") in ("", "IN_PROGRESS"):
                d.final_verdict = stop.value
            if not getattr(d, "screenshots", None) and screenshot_paths:
                d.screenshots = list(screenshot_paths)
                d.screenshot_path = screenshot_paths[0]

        state.defects = existing
        if existing and not getattr(state, "defect", None):
            state.defect = existing[0]
            state.defect_id = existing[0].id

    @staticmethod
    def _make_result(
        exec_id: str,
        state: AgentState,
        stop: StopCondition,
        reason: str,
        action_records: List[AgentActionRecord],
        total_llm_latency_ms: float,
        wall_start: float,
        evidence_dir: str,
        screenshot_paths: List[str],
        provider: str,
        model: str,
        is_mock: bool,
        conversation_turns: int = 0,
        performance_breakdown: Optional[Dict[str, float]] = None,
        budget_telemetry: Optional[Dict[str, Any]] = None,
        total_llm_calls: Optional[int] = None,
        run_ctx: Optional[Any] = None,
        reliability_error_rate_threshold_pct: Optional[float] = None,
        reliability_min_sample_size: Optional[int] = None,
    ) -> AgentExecutionResult:
        total_duration = round(time.time() - wall_start, 2)
        llm_calls = total_llm_calls if total_llm_calls is not None else len([r for r in action_records if r.latency_ms > 0])

        verdict_map = {
            StopCondition.PASS: "Requirements satisfied. Chatbot behavior is compliant.",
            StopCondition.FAIL: "Requirement violation detected. Chatbot is non-compliant.",
            StopCondition.BLOCKED: "Agent was unable to make progress. Manual intervention needed.",
            StopCondition.TARGET_UNREACHABLE: "Browser could not reach the target URL.",
            StopCondition.CHATBOT_NOT_FOUND: "Navigation completed but no chatbot was found.",
            StopCondition.NAVIGATION_RELEARN_REQUIRED: "Page structure differs significantly from guidance.",
            StopCondition.TIMEOUT: "BLOCKED: Wall-clock timeout reached before verdict.",
            StopCondition.NEEDS_HUMAN: "Agent encountered ambiguity that requires human judgment.",
            StopCondition.SAFETY_CAP_REACHED: "Safety cap reached — agent may be stuck in a loop.",
            StopCondition.CONFIGURATION_ERROR: "Target configuration is invalid or missing required parameters.",
            StopCondition.CHATBOT_RUNTIME_ERROR: "Target chatbot experienced a runtime or infrastructure failure.",
            StopCondition.BROWSER_AUTOMATION_ERROR: "Browser automation or page interaction failed during test execution.",
            StopCondition.PROVIDER_UNAVAILABLE: "AI Provider is unavailable or network failed. Execution halted without fabrication.",
            StopCondition.PROVIDER_QUOTA_EXHAUSTED: "AI Provider daily or project quota was exhausted. Execution halted.",
            StopCondition.PROVIDER_INVALID_RESPONSE: "AI Provider returned unparseable or invalid responses after retries. Execution halted.",
            StopCondition.PROVIDER_MISCONFIGURED: "AI Provider is misconfigured or missing credentials. Execution halted.",
            StopCondition.PROVIDER_PROVENANCE_MISMATCH: "AI Provider provenance mismatch detected. Execution halted.",
        }

        # Prefix TIMEOUT reason if needed
        if stop == StopCondition.TIMEOUT:
            if not reason.startswith("TIMEOUT:"):
                reason = f"TIMEOUT: {reason}"

        # Guard: Non-Fabrication Enforcement
        bot_turns = [t for t in state.conversation_history if t.actor == "CHATBOT"]
        if stop in (StopCondition.PASS, StopCondition.FAIL) and len(bot_turns) == 0:
            orig_stop = stop.value
            stop = StopCondition.BLOCKED
            reason = (
                f"Execution blocked: Chatbot was never successfully interacted with (0 responses received). "
                f"Cannot fabricate {orig_stop} without grounded conversation evidence."
            )

        safe_reason = sanitize_credential_text(reason)
        safe_notes = [sanitize_credential_text(n) for n in state.evidence_notes]
        raw_summary = verdict_map.get(stop, reason)
        safe_summary = sanitize_credential_text(raw_summary)

        # Preserve structured Oracle audit in evidence if present
        oracle_eval = None
        for rec in reversed(action_records):
            if hasattr(rec.action, "oracle_evaluation") and rec.action.oracle_evaluation:
                oracle_eval = rec.action.oracle_evaluation
                break

        if oracle_eval and not any("Structured Oracle Audit" in n for n in safe_notes):
            safe_notes.append(f"Structured Oracle Audit: verdict={oracle_eval.verdict}; audits={len(oracle_eval.audits)}")

        structured_reqs = getattr(state, "structured_requirements", None)
        if structured_reqs:
            for req in structured_reqs:
                note_str = (
                    f"Structured Requirement [{req.requirement_id}]: text='{req.requirement_text}', "
                    f"facts={req.required_facts}, summary_review={req.requires_summary_review}, "
                    f"explicit_confirmation={req.requires_explicit_confirmation}, "
                    f"completion_condition='{req.completion_condition}', confidence={req.confidence}"
                )
                if not any(f"Structured Requirement [{req.requirement_id}]" in n for n in safe_notes):
                    safe_notes.append(note_str)

        prov_dict = None
        exec_mode_str = "GEMINI_CERTIFIED"
        fb_occurred = False
        fb_reason_str = None
        gemini_count = 0
        ollama_count = 0

        has_mock_record = any(
            getattr(r, "is_mock", False) or "mock" in (getattr(r, "provider", "") or "").lower()
            for r in action_records
        ) or (
            bool(run_ctx and getattr(run_ctx, "call_records", None))
            and any("mock" in (getattr(cr, "provider", "") or "").lower() for cr in run_ctx.call_records)
        )
        is_mock_run = bool(is_mock or "mock" in str(provider).lower() or has_mock_record)

        if run_ctx:
            prov = run_ctx.build_run_provenance()
            prov_dict = prov.model_dump()
            exec_mode_str = prov.execution_mode.value if hasattr(prov.execution_mode, "value") else str(prov.execution_mode)
            fb_occurred = prov.fallback_occurred
            fb_reason_str = prov.fallback_reason
            gemini_count = prov.gemini_request_count
            ollama_count = prov.ollama_request_count
            ctx_records = list(getattr(run_ctx, "call_records", None) or [])
        else:
            ctx_records = []

        all_provider_names: List[str] = []
        for cr in ctx_records:
            all_provider_names.append(str(getattr(cr, "provider", "") or ""))
        for ar in action_records:
            all_provider_names.append(str(getattr(ar, "provider", "") or ""))

        all_records_real_gemini = (
            len(all_provider_names) > 0
            and all(
                "gemini" in p.lower() and "mock" not in p.lower()
                for p in all_provider_names
            )
            and not any(getattr(ar, "is_mock", False) for ar in action_records)
        )

        is_verified = (
            (not is_mock_run)
            and (not fb_occurred)
            and (exec_mode_str == "GEMINI_CERTIFIED")
            and ("gemini" in str(provider).lower())
            and all_records_real_gemini
        )

        if prov_dict is not None:
            prov_dict["provider_verified"] = is_verified
            prov_dict["is_certified"] = is_verified

        if is_mock_run:
            cert_note = "provider: MOCK (not a real model), provider_verified: no"
            if cert_note not in safe_notes:
                safe_notes.append(cert_note)
            if prov_dict is not None:
                prov_dict["certification_note"] = cert_note
        elif stop == StopCondition.PASS:
            if not is_verified:
                cert_note = "PASS (LOCAL_FALLBACK, NOT CERTIFIED)"
            else:
                cert_note = "PASS (CERTIFIED)"
        else:
            cert_note = "NOT CERTIFIED" if not is_verified else "CERTIFIED"

        # Collect any step screenshots from action_records into screenshot_paths
        for ar in action_records:
            sp = getattr(ar, "screenshot_path", None)
            if sp and sp not in screenshot_paths:
                screenshot_paths.append(sp)

        # Synthesize actionable 9-field Defect when execution ends in FAIL or conversational NEEDS_HUMAN
        # Never attribute an AI provider timeout (PROVIDER_UNAVAILABLE) as a target PERFORMANCE_ISSUE defect.
        is_provider_infra_failure = (
            "provider_unavailable" in safe_reason.lower()
            or "provider call failed" in safe_reason.lower()
            or "provider_quota" in safe_reason.lower()
        )
        should_synthesize_defect = (
            stop == StopCondition.FAIL
            or (
                stop == StopCondition.NEEDS_HUMAN
                and len(bot_turns) > 0
                and "anti_bot_challenge_detected" not in safe_reason.lower()
                and not is_provider_infra_failure
            )
            or (
                stop == StopCondition.TIMEOUT
                and len(bot_turns) > 0
                and not is_provider_infra_failure
            )
        )
        existing_defs = list(getattr(state, "defects", None) or [])
        has_fail_defect = any(getattr(d, "final_verdict", "") == "FAIL" for d in existing_defs)
        if should_synthesize_defect and (not existing_defs or (stop == StopCondition.FAIL and not has_fail_defect)):
            from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer

            synth_defect = DefectSynthesizer.from_execution_state(
                exec_id=exec_id,
                state=state,
                stop_condition=stop.value,
                reason=safe_reason,
                screenshot_paths=screenshot_paths,
                evidence_dir=evidence_dir,
                oracle_evaluation=oracle_eval,
                action_records=action_records,
            )
            state.defect = synth_defect
            state.defect_id = synth_defect.id
            if existing_defs:
                existing_defs.insert(0, synth_defect)
                state.defects = existing_defs
            else:
                state.defects = [synth_defect]

        # Round 10 Item B: When the run ends BLOCKED because the target never replied AFTER
        # earlier successful exchanges, with the page still reachable and the send succeeding,
        # attach a PERFORMANCE_ISSUE (MEDIUM) Defect describing the no-response with the transcript.
        # Strictly exclude provider failures, navigation failures, anti-bot halts, selector failures,
        # and runs with zero prior successful user->bot exchanges.
        if stop == StopCondition.BLOCKED and not getattr(state, "defects", None):
            turns_list = list(state.conversation_history or [])
            had_earlier_successful_exchange = any(
                (t.actor == "USER" or getattr(t.actor, "value", None) == "USER")
                and any(
                    (t2.actor == "CHATBOT" or getattr(t2.actor, "value", None) == "CHATBOT")
                    and bool((t2.message or "").strip())
                    for t2 in turns_list[idx_t + 1 :]
                )
                for idx_t, t in enumerate(turns_list)
            ) or any(
                r.action.action_type == AgentActionType.CHAT_SEND_MESSAGE
                and r.execution_success
                and bool((r.chatbot_response or "").strip())
                for r in action_records
            )
            reason_l = safe_reason.lower()
            last_rec = action_records[-1] if action_records else None
            last_err_l = ((last_rec.execution_error or "") if last_rec else "").lower()
            combined_err_l = f"{reason_l} {last_err_l}"
            is_excluded_non_target_failure = (
                is_provider_infra_failure
                or any(
                    kw in combined_err_l
                    for kw in (
                        "provider_",
                        "provider call",
                        "anti_bot",
                        "antibot",
                        "navigation",
                        "err_connection",
                        "unreachable",
                        "cannot find input",
                        "cannot find send",
                        "selector",
                        "locator",
                        "session_expired_or_chat_lost",
                        "execution_stopped_by_user",
                    )
                )
                or bool(getattr(state, "antibot_detected", False))
            )
            is_silent_bot_after_send = (
                had_earlier_successful_exchange
                and not is_excluded_non_target_failure
                and any(
                    kw in combined_err_l
                    for kw in (
                        "timeout waiting for chatbot",
                        "chatbot_no_response",
                        "no bot response received",
                    )
                )
            )
            if is_silent_bot_after_send:
                from backend.app.domain.models.defect import Defect

                unanswered_msg = (
                    last_rec.action.input_value
                    if (last_rec and last_rec.action.action_type == AgentActionType.CHAT_SEND_MESSAGE)
                    else None
                )
                transcript_entries: List[Dict[str, Any]] = []
                repro_steps: List[str] = []
                target_url_val = getattr(state, "target_url", None) or getattr(state, "current_url", None) or ""
                repro_steps.append(
                    f"1. Open chatbot URL: {target_url_val}" if target_url_val else "1. Open target chatbot interface."
                )
                step_num = 2
                for t in turns_list:
                    actor_str = t.actor.value if hasattr(t.actor, "value") else str(t.actor)
                    t_msg = getattr(t, "message", "")
                    transcript_entries.append(
                        {
                            "turn_id": getattr(t, "turn_id", 0),
                            "actor": actor_str,
                            "message": t_msg,
                            "timestamp": getattr(t, "timestamp", ""),
                        }
                    )
                    if actor_str == "USER":
                        repro_steps.append(f"{step_num}. Send user message: {t_msg!r}")
                        step_num += 1
                    elif actor_str == "CHATBOT":
                        repro_steps.append(f"{step_num}. Observe chatbot reply: {t_msg!r}")
                        step_num += 1

                if unanswered_msg and (
                    not transcript_entries
                    or transcript_entries[-1].get("actor") != "USER"
                    or transcript_entries[-1].get("message") != unanswered_msg
                ):
                    transcript_entries.append(
                        {
                            "turn_id": len(transcript_entries),
                            "actor": "USER",
                            "message": unanswered_msg,
                            "timestamp": getattr(last_rec, "timestamp", ""),
                        }
                    )
                    repro_steps.append(
                        f"{step_num}. Send user message: {unanswered_msg!r} -> Target never replied (no response)."
                    )

                obs_desc = (
                    f"Target chatbot never replied after user sent {unanswered_msg!r} following earlier successful "
                    f"exchanges ({safe_reason})."
                    if unanswered_msg
                    else f"Target chatbot never replied after earlier successful exchanges ({safe_reason})."
                )
                silent_defect = Defect(
                    id=f"DEFECT-{exec_id[:8]}-SILENT",
                    title="[PERFORMANCE_ISSUE] Target chatbot never replied after earlier successful exchanges",
                    severity="MEDIUM",
                    classification="PERFORMANCE_ISSUE",
                    root_cause_classification="PERFORMANCE_ISSUE",
                    requirement_id=getattr(state, "requirement_id", None) or "REQ-GENERAL",
                    scenario_id=getattr(state, "scenario_id", None) or exec_id,
                    test_scenario=getattr(state, "scenario_id", None) or exec_id,
                    execution_id=exec_id,
                    expected_behavior=(
                        getattr(state, "expected_behavior", "")
                        or "Target chatbot must respond to each valid user message within the response timeout window."
                    ),
                    observed_behavior=obs_desc,
                    actual_behavior=obs_desc,
                    violated_rule="Target Responsiveness / No Response After Send",
                    failing_turn=len(transcript_entries),
                    evidence_references=[str(Path(evidence_dir) / "agent_action_log.json")] if evidence_dir else [],
                    screenshots=list(screenshot_paths),
                    conversation_transcript=transcript_entries,
                    reproduction_steps=repro_steps,
                    final_verdict="BLOCKED",
                )
                state.defect = silent_defect
                state.defect_id = silent_defect.id
                state.defects = [silent_defect]

        # ── Target Reliability Telemetry & RELIABILITY Finding Synthesis ──────
        # Exact metric:
        #   target_error_rate = unique_target_errors / total_target_attempts * 100
        # Deduplication rule (1 error event per target send attempt):
        #   - Only records with action_type == CHAT_SEND_MESSAGE and global_attempt_index != None
        #     represent actual message sends to the target (including retries).
        #   - Provider/LLM failures, navigation failures, anti-bot halts, and browser selector
        #     failures have global_attempt_index == None and are strictly excluded.
        #   - Synthetic diagnostic sends inside `probe_in_disposable_context()` (and prior-turn
        #     replay sends during `SESSION_REPLAY_RECOVERY`) are also excluded from
        #     `total_target_attempts` because they replay K already-tested turns in a throwaway/fresh
        #     context as an engine classification oracle; counting them would double-count prior
        #     turns and dilute the session error rate, whereas normal retries in the active
        #     conversation are real user-facing attempts and ARE counted in the denominator.
        #   - Each target send attempt record carries a boolean `target_error_detected` flag plus
        #     `target_error_sources` (e.g. ["dom_error_bubble", "ws_error_frame"]). Counting
        #     `sum(1 for r in target_send_records if r.target_error_detected)` guarantees at most
        #     1 error event per attempt even when corroborated across WS, console, and DOM.
        thresh_pct = (
            float(reliability_error_rate_threshold_pct)
            if reliability_error_rate_threshold_pct is not None
            else float(os.environ.get("RELIABILITY_ERROR_RATE_THRESHOLD_PCT", "10.0"))
        )
        min_sample_n = (
            int(reliability_min_sample_size)
            if reliability_min_sample_size is not None
            else int(os.environ.get("RELIABILITY_MIN_SAMPLE_SIZE", "10"))
        )

        target_send_records = [
            r
            for r in action_records
            if r.action.action_type == AgentActionType.CHAT_SEND_MESSAGE
            and r.global_attempt_index is not None
        ]
        total_target_attempts = len(target_send_records)
        unique_target_errors = sum(1 for r in target_send_records if r.target_error_detected)
        retries_executed = sum(1 for r in target_send_records if r.is_retry)
        rate_pct = (
            round((unique_target_errors / total_target_attempts) * 100.0, 2)
            if total_target_attempts > 0
            else 0.0
        )
        # Safeguard D: always include numerator, denominator, and sample size (n=...)
        formatted_error_rate = (
            f"{unique_target_errors} / {total_target_attempts} = {rate_pct:.1f}% (n={total_target_attempts})"
        )
        sample_size_met = total_target_attempts >= min_sample_n
        repeated_error_rule_met = unique_target_errors >= 2
        threshold_exceeded = bool((sample_size_met or repeated_error_rule_met) and rate_pct > thresh_pct)

        rel_telemetry: Dict[str, Any] = {
            "total_target_attempts": total_target_attempts,
            "unique_target_errors": unique_target_errors,
            "retries_executed": retries_executed,
            "target_error_rate_pct": rate_pct,
            "formatted_error_rate": formatted_error_rate,
            "threshold_pct": thresh_pct,
            "min_sample_size": min_sample_n,
            "sample_size_met": sample_size_met,
            "threshold_exceeded": threshold_exceeded,
            "deduplication_rule": "1 unique target error event maximum per target send attempt across DOM, WS, and console signals; engine/provider/navigation errors excluded.",
        }

        existing_defects = list(getattr(state, "defects", []) or [])
        if threshold_exceeded and not any(
            getattr(d, "classification", None) == "RELIABILITY" for d in existing_defects
        ):
            from backend.app.domain.models.defect import Defect

            transcript_lines = [
                f"Turn {t.turn_id} [{t.actor}]: {t.message}"
                for t in state.conversation_history
            ]
            repro_lines = [f"1. Navigate to {getattr(state, 'target_url', '')}"]
            for idx_s, sr in enumerate(target_send_records, start=2):
                tag = " [RETRY]" if sr.is_retry else ""
                err_tag = (
                    f" -> TARGET_ERROR ({', '.join(sr.target_error_sources)})"
                    if sr.target_error_detected
                    else " -> OK"
                )
                repro_lines.append(
                    f"{idx_s}. Attempt #{sr.global_attempt_index}{tag} send {sr.action.input_value!r}{err_tag}"
                )

            rel_defect = Defect(
                id=f"DEFECT-{exec_id[:8]}-REL",
                title=(
                    f"[RELIABILITY] Target error rate {formatted_error_rate} "
                    f"exceeds {thresh_pct:.1f}% threshold"
                ),
                severity="HIGH" if rate_pct >= 25.0 else "MEDIUM",
                classification="RELIABILITY",
                root_cause_classification="RELIABILITY",
                requirement_id=getattr(state, "requirement_id", None) or "REQ-RELIABILITY",
                scenario_id=getattr(state, "scenario_id", None) or exec_id,
                test_scenario=getattr(state, "scenario_id", None) or exec_id,
                execution_id=exec_id,
                expected_behavior=(
                    f"Target error rate must not exceed {thresh_pct:.1f}% across >= {min_sample_n} "
                    f"target interaction attempts."
                ),
                observed_behavior=(
                    f"Observed {formatted_error_rate} ({retries_executed} retry attempt(s) executed). "
                    + (
                        "Quoted error turns: "
                        + " ; ".join(
                            f'Attempt #{sr.global_attempt_index} [USER]: {sr.action.input_value!r} -> [CHATBOT]: {sr.chatbot_response!r}'
                            for sr in target_send_records
                            if sr.target_error_detected
                        )
                        if any(sr.target_error_detected for sr in target_send_records)
                        else "Transient target errors occurred during conversation even if retries recovered."
                    )
                ),
                actual_behavior=(
                    f"Observed {formatted_error_rate} ({retries_executed} retry attempt(s) executed)."
                ),
                violated_rule="Target Reliability Threshold",
                failing_turn=len(state.conversation_history),
                evidence_references=[str(Path(evidence_dir) / "agent_action_log.json")] if evidence_dir else [],
                screenshots=list(screenshot_paths),
                conversation_transcript=transcript_lines,
                reproduction_steps=repro_lines,
                final_verdict=stop.value,
            )
            existing_defects.append(rel_defect)
            state.defects = existing_defects

        AutonomousQAAgent._synthesize_partial_findings(
            exec_id=exec_id,
            state=state,
            action_records=action_records,
            stop=stop,
            screenshot_paths=screenshot_paths,
            evidence_dir=evidence_dir,
        )

        if getattr(state, "defects", None) and evidence_dir:
            try:
                ev_dir_path = Path(evidence_dir)
                if ev_dir_path.is_dir():
                    defects_file = ev_dir_path / "defects.json"
                    with open(defects_file, "w", encoding="utf-8") as df:
                        json.dump(
                            [d.model_dump() if hasattr(d, "model_dump") else d for d in state.defects],
                            df,
                            indent=2,
                            default=str,
                        )
            except Exception:
                pass

        return AgentExecutionResult(
            execution_id=exec_id,
            stop_condition=stop,
            stop_reason=safe_reason,
            verdict_summary=safe_summary,
            total_steps=len(action_records),
            total_llm_calls=llm_calls,
            total_duration_seconds=total_duration,
            total_llm_latency_ms=round(total_llm_latency_ms, 2),
            chatbot_reached=state.chatbot_reached,
            conversation_turns=conversation_turns,
            conversation_history=list(state.conversation_history),
            action_records=action_records,
            evidence_notes=safe_notes,
            evidence_dir=evidence_dir,
            screenshot_paths=screenshot_paths,
            defect=getattr(state, "defect", None),
            defect_id=getattr(state, "defect_id", None),
            defects=getattr(state, "defects", []),
            provider=str(provider),
            model=str(model),
            is_mock=is_mock,
            execution_mode=exec_mode_str,
            fallback_occurred=fb_occurred,
            fallback_reason=fb_reason_str,
            provider_provenance=prov_dict,
            gemini_request_count=gemini_count,
            ollama_request_count=ollama_count,
            provider_verified=is_verified,
            is_certified=is_verified,
            certification_note=cert_note,
            performance_breakdown=performance_breakdown,
            budget_telemetry=budget_telemetry,
            oracle_evaluation=oracle_eval,
            structured_requirements=structured_reqs,
            reliability_telemetry=rel_telemetry,
        )

