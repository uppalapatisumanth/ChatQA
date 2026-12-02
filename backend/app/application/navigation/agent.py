import datetime
import time
from typing import Optional, Dict, Any, Tuple, Union
from pydantic import BaseModel
from backend.app.domain.models.navigation import (
    PageState,
    NavigationAction,
    NavigationActionType,
    AIDecisionRecord,
    ChatbotReadinessStatus,
    ScreenClassification,
    ChatReadinessState,
    NavigationReadinessDecision,
)
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.application.navigation.candidate_ranker import ElementCandidateRanker
from backend.app.application.navigation.readiness_detector import (
    LLMReadinessDetector,
    ChatbotReadinessDetector,
    validate_navigation_decision,
)
from backend.app.application.navigation.chatbot_discovery import ChatbotDiscoveryAgent
from backend.app.application.navigation.overlay_handler import OverlayHandlingAgent


class NavigationLLMChoice(BaseModel):
    selected_candidate_id: str
    confidence: float
    reasoning: str


class NavigationAgent:
    """
    Autonomous Navigation Agent ("The Brain").
    Reasons over the structured PageState and decides high-level actions (click, type, navigate)
    to discover the chatbot without hardcoded selectors.
    Integrates OverlayHandlingAgent for cookie/popup dismissal.
    Records honest AI provenance and real LLM latency (never 0.0s for real AI calls).
    """

    def __init__(
        self,
        provider: LLMProvider,
        ranker: Optional[ElementCandidateRanker] = None,
        readiness_detector: Optional[Union[LLMReadinessDetector, ChatbotReadinessDetector]] = None,
        discovery_agent: Optional[ChatbotDiscoveryAgent] = None,
        overlay_handler: Optional[OverlayHandlingAgent] = None,
    ):
        self.provider = provider
        self.ranker = ranker or ElementCandidateRanker()
        self.readiness_detector = readiness_detector or LLMReadinessDetector(provider=provider)
        self.discovery_agent = discovery_agent or ChatbotDiscoveryAgent()
        self.overlay_handler = overlay_handler or OverlayHandlingAgent()

    def decide_next_action(
        self,
        page_state: PageState,
        step_number: int,
        credentials: Optional[Dict[str, str]] = None,
    ) -> Tuple[NavigationAction, AIDecisionRecord]:
        """
        Decides the next mechanical action based on semantic screen understanding.
        Records transparent AI provenance metadata (provider, model, latency).
        """
        start_time = time.time()
        ts_now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        is_mock = isinstance(self.provider, MockProvider)
        provider_name = "MockProvider" if is_mock else self.provider.__class__.__name__
        model_name = "mock-agent" if is_mock else getattr(self.provider, "model", "generic-llm")

        credentials = credentials or {}

        # 1. Check if chatbot is already open and ready
        if isinstance(self.readiness_detector, LLMReadinessDetector):
            nav_decision = self.readiness_detector.assess_readiness(page_state)
            is_valid, _ = validate_navigation_decision(nav_decision, page_state)
            if is_valid and (
                nav_decision.screen_classification == ScreenClassification.CHAT_ACTIVE
                or nav_decision.chat_readiness == ChatReadinessState.READY
            ):
                action = NavigationAction(
                    action_type=NavigationActionType.FINISH,
                    reason=nav_decision.reasoning or "Chatbot interface is confirmed open and behaviorally ready for QA testing.",
                    confidence=nav_decision.confidence,
                )
                decision_rec = AIDecisionRecord(
                    provider=provider_name,
                    model=model_name,
                    is_mock=is_mock,
                    task="CHATBOT_READINESS_CONFIRMATION",
                    request_timestamp=ts_now,
                    latency_seconds=round(time.time() - start_time, 4),
                    decision_summary=f"Emitted FINISH: LLM readiness classified screen as {nav_decision.screen_classification.value}.",
                    confidence=nav_decision.confidence,
                )
                return action, decision_rec
        else:
            assessment = self.readiness_detector.assess_readiness(page_state)
            if assessment.status == ChatbotReadinessStatus.CHATBOT_READY:
                action = NavigationAction(
                    action_type=NavigationActionType.FINISH,
                    reason="Chatbot interface is confirmed open and behaviorally ready for QA testing.",
                    confidence=1.0,
                )
                decision_rec = AIDecisionRecord(
                    provider="ChatbotReadinessDetector",
                    model="deterministic-4-pillars",
                    is_mock=False,
                    task="CHATBOT_READINESS_CONFIRMATION",
                    request_timestamp=ts_now,
                    latency_seconds=round(time.time() - start_time, 4),
                    decision_summary="Emitted FINISH: All 4 pillars verified (message container, input, send, greeting).",
                    confidence=1.0,
                )
                return action, decision_rec

        # 2. Check for blocking overlays (Cookie banners, modal dialogs)
        dismiss_cand = self.overlay_handler.detect_blocking_overlay(page_state)
        if dismiss_cand:
            action = self.overlay_handler.create_dismiss_action(dismiss_cand)
            decision_rec = AIDecisionRecord(
                provider="OverlayHandlingAgent",
                model="semantic-overlay-reasoner",
                is_mock=False,
                task="OVERLAY_DISMISSAL",
                request_timestamp=ts_now,
                latency_seconds=round(time.time() - start_time, 4),
                decision_summary=f"Detected blocking overlay. Dismissing via safe candidate {dismiss_cand.id} ('{dismiss_cand.accessible_name or dismiss_cand.text}')",
                confidence=action.confidence,
            )
            return action, decision_rec

        # 3. Screen: LOGIN
        if page_state.inferred_screen_type == "LOGIN":
            login_elements = self.ranker.rank_for_login(page_state)
            user_field = login_elements.get("username_field")
            pass_field = login_elements.get("password_field")
            submit_btn = login_elements.get("submit_button")

            username_val = credentials.get("username", "testuser@example.com")
            password_val = credentials.get("password", "SecurePassword123!")

            user_has_value = bool((user_field.current_value or "").strip()) if user_field else False
            pass_has_value = bool((pass_field.current_value or "").strip()) if pass_field else False

            if user_field and not user_has_value:
                action = NavigationAction(
                    action_type=NavigationActionType.TYPE,
                    target_candidate_id=user_field.id,
                    input_value=username_val,
                    reason=f"Identified login identifier input '{user_field.accessible_name or user_field.placeholder}'",
                    confidence=0.92,
                )
            elif pass_field and not pass_has_value:
                action = NavigationAction(
                    action_type=NavigationActionType.TYPE,
                    target_candidate_id=pass_field.id,
                    input_value=password_val,
                    reason=f"Identified password input '{pass_field.accessible_name or pass_field.placeholder}'",
                    confidence=0.95,
                )
            elif submit_btn:
                action = NavigationAction(
                    action_type=NavigationActionType.CLICK,
                    target_candidate_id=submit_btn.id,
                    reason=f"Identified login submit button '{submit_btn.text or submit_btn.accessible_name}'",
                    confidence=0.90,
                )
            else:
                action = NavigationAction(
                    action_type=NavigationActionType.WAIT,
                    reason="Waiting for login form elements to stabilize.",
                    confidence=0.5,
                )

            decision_rec = AIDecisionRecord(
                provider="ElementCandidateRanker",
                model="deterministic-form-heuristics",
                is_mock=False,
                task="LOGIN_NAVIGATION",
                request_timestamp=ts_now,
                latency_seconds=round(time.time() - start_time, 4),
                decision_summary=f"Login flow action: {action.action_type.value} on {action.target_candidate_id}",
                confidence=action.confidence,
            )
            return action, decision_rec

        # 4. Screen: DASHBOARD (Navigate towards Support / Help Center)
        if page_state.inferred_screen_type == "DASHBOARD":
            nav_options = self.ranker.rank_for_navigation(page_state, "Support")
            if nav_options:
                best_nav, score, rationale = nav_options[0]
                action = NavigationAction(
                    action_type=NavigationActionType.CLICK,
                    target_candidate_id=best_nav.id,
                    reason=f"Navigating from Dashboard to Support section via '{best_nav.text or best_nav.accessible_name}'",
                    confidence=score,
                )
                decision_rec = AIDecisionRecord(
                    provider="ElementCandidateRanker",
                    model="deterministic-nav-heuristics",
                    is_mock=False,
                    task="PORTAL_NAVIGATION",
                    request_timestamp=ts_now,
                    latency_seconds=round(time.time() - start_time, 4),
                    decision_summary=f"Navigating to support section via {best_nav.id}",
                    confidence=score,
                )
                return action, decision_rec

        # 5. Screen: SUPPORT or GENERAL (Discover Chatbot Trigger)
        chat_triggers = self.discovery_agent.discover_candidate_triggers(page_state)
        if chat_triggers:
            # Layer 2: Evaluate confidence delta
            best_trigger, top_score, rationale = chat_triggers[0]
            is_ambiguous = False
            if len(chat_triggers) > 1:
                second_score = chat_triggers[1][1]
                delta = top_score - second_score
                # Ambiguity exists if delta is small (< 0.20) and top score isn't overwhelmingly high (< 0.85)
                if delta < 0.20 and top_score < 0.85:
                    is_ambiguous = True

            # Layer 3: Fast AI Model when ambiguity exists
            if not is_mock and is_ambiguous:
                try:
                    candidates_summary = [
                        {"id": c[0].id, "text": c[0].text, "aria": c[0].accessible_name, "score": c[1], "rationale": c[2]}
                        for c in chat_triggers[:3]
                    ]
                    prompt = (
                        f"You are an autonomous QA engineer navigating a web portal.\n"
                        f"Screen title: {page_state.title}\n"
                        f"URL: {page_state.url}\n"
                        f"Ambiguous chatbot launcher candidates:\n{candidates_summary}\n\n"
                        f"Choose the candidate ID that opens a live interactive conversational chatbot (not static docs or FAQs)."
                    )
                    from backend.app.infrastructure.llm.provider_executor import ProviderExecutor
                    executor = ProviderExecutor(
                        provider=self.provider,
                        provider_name=provider_name,
                        model=model_name,
                    )
                    llm_choice, call_rec = executor.execute_structured(
                        prompt=prompt,
                        response_model=NavigationLLMChoice,
                        system_prompt="Return the chosen candidate ID and reasoning in valid JSON matching the schema.",
                        task="NAVIGATION_CHATBOT_DISCOVERY",
                    )
                    telemetry = self.provider.get_last_telemetry()
                    target_cand = next((c[0] for c in chat_triggers if c[0].id == llm_choice.selected_candidate_id), chat_triggers[0][0])
                    action = NavigationAction(
                        action_type=NavigationActionType.CLICK,
                        target_candidate_id=target_cand.id,
                        reason=f"LLM chosen launcher '{target_cand.text or target_cand.accessible_name}': {llm_choice.reasoning}",
                        confidence=llm_choice.confidence,
                    )
                    decision_rec = AIDecisionRecord(
                        provider=provider_name,
                        model=model_name,
                        is_mock=False,
                        task="NAVIGATION_CHATBOT_DISCOVERY",
                        request_timestamp=telemetry.request_start if telemetry else ts_now,
                        latency_seconds=(telemetry.latency_ms / 1000.0) if telemetry else round(time.time() - start_time, 4),
                        decision_summary=f"Layer 3 AI resolved ambiguity -> {target_cand.id}: {llm_choice.reasoning}",
                        confidence=llm_choice.confidence,
                    )
                    return action, decision_rec
                except Exception:
                    pass

            action = NavigationAction(
                action_type=NavigationActionType.CLICK,
                target_candidate_id=best_trigger.id,
                reason=f"Discovered chat trigger candidate '{best_trigger.text or best_trigger.accessible_name}' ({rationale})",
                confidence=top_score,
            )
            decision_rec = AIDecisionRecord(
                provider="ChatbotDiscoveryAgent",
                model="semantic-conversational-signals",
                is_mock=False,
                task="CHATBOT_DISCOVERY",
                request_timestamp=ts_now,
                latency_seconds=round(time.time() - start_time, 4),
                decision_summary=f"Layer 2 semantic ranking selected {best_trigger.id} (confidence: {top_score:.2f})",
                confidence=top_score,
            )
            return action, decision_rec

        # 6. Fallback navigation if general screen
        nav_options = self.ranker.rank_for_navigation(page_state, "Support")
        if nav_options:
            best_nav, score, rationale = nav_options[0]
            action = NavigationAction(
                action_type=NavigationActionType.CLICK,
                target_candidate_id=best_nav.id,
                reason=f"Navigating to support area via '{best_nav.text or best_nav.accessible_name}'",
                confidence=score,
            )
            decision_rec = AIDecisionRecord(
                provider="ElementCandidateRanker",
                model="deterministic-nav-heuristics",
                is_mock=False,
                task="PORTAL_NAVIGATION",
                request_timestamp=ts_now,
                latency_seconds=round(time.time() - start_time, 4),
                decision_summary=f"Navigating to support section via {best_nav.id}",
                confidence=score,
            )
            return action, decision_rec

        # 7. Default fallback
        action = NavigationAction(
            action_type=NavigationActionType.WAIT,
            reason="No clear action candidate identified; waiting for page stabilization.",
            confidence=0.4,
        )
        decision_rec = AIDecisionRecord(
            provider="NavigationAgent",
            model="stabilization-wait",
            is_mock=is_mock,
            task="NAVIGATION_FALLBACK",
            request_timestamp=ts_now,
            latency_seconds=round(time.time() - start_time, 4),
            decision_summary="Emitted WAIT fallback.",
            confidence=0.4,
        )
        return action, decision_rec
