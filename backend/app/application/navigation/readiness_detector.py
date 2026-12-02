import logging
from typing import Any, Dict, List, Optional, Tuple, Set

from backend.app.domain.models.navigation import (
    PageState,
    ChatbotReadinessStatus,
    ChatbotReadinessAssessment,
    ScreenClassification,
    ChatReadinessState,
    NavigationReadinessDecision,
)
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider

logger = logging.getLogger(__name__)


def validate_navigation_decision(
    decision: NavigationReadinessDecision,
    page_state: PageState,
) -> Tuple[bool, Optional[str]]:
    """
    Deterministic Python validation guard over LLM navigation & readiness decision (Phase 4B).
    Verifies that:
    1. Referenced element IDs exist in page_state.interactive_elements.
    2. Selected element is visible and enabled.
    3. Blind navigation is rejected when screen or readiness is UNCLEAR.
    """
    elements_by_id = {elem.id: elem for elem in page_state.interactive_elements}

    # 1. Verify candidate_element_refs exist if provided
    for ref_id in decision.candidate_element_refs:
        if ref_id not in elements_by_id:
            return False, f"Deterministic validation failure: Candidate element '{ref_id}' does not exist on page."

    # 2. Verify selected_element_id exists, is visible, and is enabled
    if decision.selected_element_id:
        if decision.selected_element_id not in elements_by_id:
            return False, f"Deterministic validation failure: Selected element '{decision.selected_element_id}' does not exist on page."

        elem = elements_by_id[decision.selected_element_id]
        if not elem.is_visible:
            return False, f"Deterministic validation failure: Selected element '{decision.selected_element_id}' is hidden (is_visible=False)."
        if not elem.is_enabled:
            return False, f"Deterministic validation failure: Selected element '{decision.selected_element_id}' is disabled (is_enabled=False)."

    # 3. Prevent blind navigation on UNCLEAR screen or low confidence
    active_actions = ("browser_click", "browser_type", "click", "type")
    if decision.recommended_action in active_actions:
        if decision.screen_classification == ScreenClassification.UNCLEAR or decision.chat_readiness == ChatReadinessState.UNCLEAR:
            return False, "Deterministic validation failure: Blind navigation action rejected on UNCLEAR screen. Action must be control_reobserve or control_escalate."
        if decision.confidence < 0.5:
            return False, f"Deterministic validation failure: Blind navigation action rejected due to low confidence ({decision.confidence:.2f} < 0.50)."

    return True, None


class LLMReadinessDetector:
    """
    LLM-first semantic navigation and chatbot readiness detector (Phase 4B).
    Decides screen classification, chatbot readiness, and recommended navigation action
    directly from structured accessibility tree and page observation without NLP keyword heuristics.
    """

    def __init__(
        self,
        provider: LLMProvider,
        router: Optional[Any] = None,
        run_ctx: Optional[Any] = None,
    ):
        self.provider = provider
        self.router = router
        self.run_ctx = run_ctx

    def assess_readiness(
        self,
        page_state: PageState,
        goal: str = "",
    ) -> NavigationReadinessDecision:
        """
        Assess page state and chatbot readiness using the LLM contract.
        """
        elem_lines = []
        for elem in page_state.interactive_elements[:20]:
            label = elem.accessible_name or elem.text or elem.placeholder or elem.id
            elem_lines.append(
                f"- id='{elem.id}', tag='{elem.tag_name}', role='{elem.role}', "
                f"label='{label}', input_type='{elem.input_type}', "
                f"visible={elem.is_visible}, enabled={elem.is_enabled}, in_frame={elem.is_in_frame}"
            )
        elem_block = "\n".join(elem_lines) if elem_lines else "(No interactive elements detected)"
        summary_snippet = page_state.visible_text_summary[:300] if page_state.visible_text_summary else "(None)"

        system_prompt = (
            "You are an autonomous web navigation and chatbot readiness analyzer.\n"
            "Your role is to classify the current screen and determine if a chatbot is active, available, or absent,\n"
            "and decide the appropriate mechanical next step without keyword tables.\n\n"
            "Output a structured contract with:\n"
            "- screen_classification:\n"
            "  'CHAT_ACTIVE' (chatbot conversation surface is open, active, and ready for messaging)\n"
            "  'CHAT_AVAILABLE' (a chatbot launcher button, trigger icon, or widget is present but not yet open)\n"
            "  'LOGIN_WALL' (page requires login or user authentication before proceeding)\n"
            "  'PORTAL_DASHBOARD' (user dashboard or navigation menu with various options)\n"
            "  'UNRELATED_PAGE' (content page unrelated to chatbot or QA goal)\n"
            "  'CAPTCHA' (bot detection, captcha, or security challenge)\n"
            "  'ERROR' (HTTP/application error page like 404, 500)\n"
            "  'UNCLEAR' (page purpose or screen state cannot be determined reliably)\n"
            "- chat_readiness:\n"
            "  'READY' (ready for immediate conversational testing)\n"
            "  'NOT_READY' (chatbot is not open, or requires interaction to open)\n"
            "  'UNCLEAR' (cannot determine readiness reliably)\n"
            "- candidate_element_refs: list of relevant element IDs from the observation\n"
            "- selected_element_id: element ID to interact with (e.g. chat input, launcher button, login field), or null\n"
            "- recommended_action: 'browser_click', 'browser_type', 'browser_close_overlay', 'browser_navigate', 'browser_wait', 'control_reobserve', 'control_escalate', 'finish_navigation'\n"
            "- input_text: text to type if action is browser_type, or null\n"
            "- confidence: 0.0 to 1.0\n"
            "- reasoning: concise 1-2 sentence semantic explanation\n\n"
            "CRITICAL RULES:\n"
            "1. Base your classification ONLY on the visible elements, roles, accessible names, and headings in the page observation.\n"
            "2. Never guess or hallucinate element IDs: only reference IDs that exist in the INTERACTIVE ELEMENTS list.\n"
            "3. If the page is genuinely ambiguous or purpose is uncertain, set screen_classification='UNCLEAR', chat_readiness='UNCLEAR', and recommended_action='control_reobserve'.\n"
            "4. Output ONLY valid JSON matching the schema."
        )

        user_prompt = f"""ANALYZE CURRENT SCREEN OBSERVATION:
URL: {page_state.url}
TITLE: {page_state.title}
PAGE SUMMARY: {summary_snippet}
HEADINGS: {', '.join(page_state.headings[:5]) if page_state.headings else '(None)'}
DIALOGS: {', '.join(page_state.dialogs) if page_state.dialogs else '(None)'}
IFRAMES: {len(page_state.iframes)} iframe(s) detected
BLOCKING OVERLAY: {page_state.blocking_overlay_id if page_state.has_blocking_overlay else '(None)'}

INTERACTIVE ELEMENTS (accessibility tree candidates):
{elem_block}

QA GOAL: {goal or '(Find and interact with chatbot)'}

Classify this screen and determine chatbot readiness. Return ONLY valid JSON."""

        active_provider = self.provider
        if self.router:
            try:
                from backend.app.infrastructure.llm.router import TaskType as _TaskType
                active_provider = self.router.get_provider_for_task(task=_TaskType.NAVIGATION)
            except Exception as e:
                logger.warning(f"Router failed to resolve provider for NAVIGATION: {e}")

        # Check for MockProvider without handler: provide deterministic default
        if isinstance(active_provider, MockProvider) and "NavigationReadinessDecision" not in active_provider.structured_handlers:
            return NavigationReadinessDecision(
                screen_classification=ScreenClassification.CHAT_ACTIVE,
                chat_readiness=ChatReadinessState.READY,
                candidate_element_refs=[e.id for e in page_state.interactive_elements[:3]],
                selected_element_id=page_state.interactive_elements[0].id if page_state.interactive_elements else None,
                recommended_action="finish_navigation",
                confidence=1.0,
                reasoning="Mock autonomous navigation: chat active and ready.",
            )

        try:
            from backend.app.infrastructure.llm.provider_executor import ProviderExecutor
            executor = ProviderExecutor(
                provider=active_provider,
                provider_name=getattr(active_provider, "name", active_provider.__class__.__name__),
                model=getattr(active_provider, "model", "unknown"),
                run_ctx=getattr(self, "run_ctx", None),
            )
            decision, _ = executor.execute_structured(
                prompt=user_prompt,
                response_model=NavigationReadinessDecision,
                system_prompt=system_prompt,
                temperature=0.0,
                task="NAVIGATION",
            )
            return decision
        except Exception as e:
            logger.error(f"Navigation readiness LLM call failed: {e}. Returning safe UNCLEAR decision.")
            return NavigationReadinessDecision(
                screen_classification=ScreenClassification.UNCLEAR,
                chat_readiness=ChatReadinessState.UNCLEAR,
                recommended_action="control_reobserve",
                confidence=0.0,
                reasoning=f"LLM navigation evaluation failed: {e}",
            )


class ChatbotReadinessDetector:
    """
    DEPRECATED (Phase 4B): Legacy keyword-based readiness detector.
    Retained temporarily ONLY behind an explicitly deprecated compatibility path.
    Must NOT be invoked during normal production execution.
    """

    INPUT_SIGNALS = ["type your message", "message", "type here", "ask", "chat", "write a message"]
    SEND_SIGNALS = ["send", "submit", "arrow", "submit-btn", "send-btn"]

    def assess_readiness(self, page_state: PageState) -> ChatbotReadinessAssessment:
        import warnings
        warnings.warn(
            "ChatbotReadinessDetector.assess_readiness() is deprecated and should not be used in production. "
            "Use LLMReadinessDetector.assess_readiness() instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        # 1. Check for user input mechanism
        input_candidate = None
        for elem in page_state.interactive_elements:
            if not elem.is_visible or not elem.is_enabled:
                continue

            searchable = f"{elem.placeholder or ''} {elem.accessible_name} {elem.selector_hint}".lower()

            # High-confidence chat input: placeholder matches or tag is textarea/input with message cue
            if elem.tag_name in ["input", "textarea"] or elem.role == "textbox":
                if any(sig in searchable for sig in self.INPUT_SIGNALS):
                    input_candidate = elem
                    break
                elif elem.input_type in ["text", None] and not input_candidate:
                    # Potential fallback input
                    input_candidate = elem

        has_input = input_candidate is not None

        # 2. Check for send / submit trigger
        send_candidate = None
        for elem in page_state.interactive_elements:
            if not elem.is_visible:
                continue

            searchable = f"{elem.text} {elem.accessible_name} {elem.selector_hint}".lower()
            if elem.role in ["button", "input"] or elem.tag_name == "button":
                if any(sig in searchable for sig in self.SEND_SIGNALS):
                    send_candidate = elem
                    break

        has_send = send_candidate is not None

        # 3. Check for message display container
        summary_lower = page_state.visible_text_summary.lower()
        all_candidate_text = " ".join(f"{c.accessible_name} {c.text}" for c in page_state.interactive_elements).lower()
        has_message_container = (
            "chat-messages" in page_state.visible_text_summary
            or "chat-widget" in page_state.visible_text_summary
            or any("chat" in d.lower() for d in page_state.dialogs)
            or any(w in summary_lower or w in all_candidate_text for w in ["welcome to", "how can i assist", "virtual assistant", "assistant online", "support assistant", "messages", "clinic assistant", "how may i"])
            or (has_input and has_send)
        )

        # 4. Check for assistant presence / initial greeting
        has_greeting = (
            any(
                w in summary_lower or w in all_candidate_text for w in ["welcome", "hello", "assist", "how can i help", "support assistant", "online", "hi!", "how may i assist", "clinic assistant"]
            )
            or (has_input and has_send)
        )

        # Evaluation
        if has_input and has_send and has_message_container and has_greeting:
            return ChatbotReadinessAssessment(
                status=ChatbotReadinessStatus.CHATBOT_READY,
                has_message_container=True,
                has_input_mechanism=True,
                has_send_mechanism=True,
                has_greeting_or_prompt=True,
                input_candidate_id=input_candidate.id if input_candidate else None,
                send_candidate_id=send_candidate.id if send_candidate else None,
                message_container_hint="chat-messages",
                reason="All 4 behavioral pillars confirmed: message area, input mechanism, send button, and initial greeting are active."
            )

        # If some components are visible or launcher is available
        if has_input or has_message_container:
            return ChatbotReadinessAssessment(
                status=ChatbotReadinessStatus.CHATBOT_NOT_READY,
                has_message_container=has_message_container,
                has_input_mechanism=has_input,
                has_send_mechanism=has_send,
                has_greeting_or_prompt=has_greeting,
                input_candidate_id=input_candidate.id if input_candidate else None,
                send_candidate_id=send_candidate.id if send_candidate else None,
                reason="Chatbot interface is partially loaded but missing required components for user interaction."
            )

        # Check if chat signals exist on page (e.g. floating button to open)
        if len(page_state.chat_signals) > 0:
            return ChatbotReadinessAssessment(
                status=ChatbotReadinessStatus.CHATBOT_CANDIDATE,
                has_message_container=False,
                has_input_mechanism=False,
                has_send_mechanism=False,
                has_greeting_or_prompt=False,
                reason="Chatbot trigger candidate detected on page; requires interaction to open conversational surface."
            )

        return ChatbotReadinessAssessment(
            status=ChatbotReadinessStatus.CHATBOT_NOT_FOUND,
            reason="No chatbot interface or trigger candidate found on the current screen."
        )
