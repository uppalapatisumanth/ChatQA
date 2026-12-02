from typing import Optional, List, Tuple
from backend.app.domain.models.navigation import PageState, UIElementCandidate


class ChatbotDiscoveryAgent:
    """
    ChatbotDiscoveryAgent analyzes page states and state transitions to discover
    conversational chatbot surfaces without hardcoded selectors.
    """

    def discover_candidate_triggers(
        self, page_state: PageState
    ) -> List[Tuple[UIElementCandidate, float, str]]:
        """
        Discovers UI elements likely to trigger or launch a chatbot.
        Discovers launchers across varied wording ('Chat', 'Ask Assistant', 'Need Help?'),
        accessible icons (SVG with aria-label), and iframe-hosted triggers.
        """
        triggers: List[Tuple[UIElementCandidate, float, str]] = []

        for elem in page_state.interactive_elements:
            # Skip candidates located inside modal/cookie overlay
            if elem.is_overlay:
                continue

            text_combo = f"{elem.accessible_name} {elem.text} {elem.placeholder or ''}".lower()
            confidence = 0.0
            reasons = []

            # 1. Conversational intent signals
            has_conversational_signal = False
            for signal, weight in [
                ("chat", 0.55),
                ("assistant", 0.50),
                ("ask", 0.40),
                ("talk", 0.35),
                ("message", 0.35),
                ("live support", 0.45),
                ("help desk", 0.35),
                ("need help", 0.35),
                ("help", 0.25),
                ("support", 0.25),
            ]:
                if signal in text_combo:
                    confidence += weight
                    reasons.append(f"Conversational signal '{signal}'")
                    has_conversational_signal = True

            if not has_conversational_signal:
                continue

            # Penalty for static documentation / FAQ links to disambiguate from real chatbots
            for doc_cue in ["faq", "article", "guide", "documentation", "browse", "docs", "knowledge base", "knowledge"]:
                if doc_cue in text_combo and not any(w in text_combo for w in ["assistant", "chat", "live"]):
                    confidence -= 0.35
                    reasons.append(f"Reduced confidence: static doc cue '{doc_cue}'")

            # 2. Geometry bonus: check viewport-relative position (floating bottom-right or bottom-left)
            if elem.viewport_relative:
                vr = elem.viewport_relative
                y_pct = vr.get("y_pct", 0)
                x_pct = vr.get("x_pct", 0)
                if y_pct > 0.4 and (x_pct > 0.55 or x_pct < 0.25):
                    confidence += 0.20
                    reasons.append("Widget geometry: floating bottom corner")
            elif elem.bounding_box:
                bb = elem.bounding_box
                if bb.get("y", 0) > 200 and bb.get("x", 0) > 150:
                    confidence += 0.15
                    reasons.append("Widget geometry: offset position")

            # 3. Interactive role
            if elem.role in ["button", "dialog", "link", "a"]:
                confidence += 0.1
                reasons.append(f"Interactive role: {elem.role}")

            # 4. Frame bonus: If inside an accessible iframe dedicated to support
            if elem.is_in_frame:
                confidence += 0.1
                reasons.append("Hosted in iframe")

            if confidence >= 0.3:
                triggers.append((elem, min(confidence, 1.0), "; ".join(reasons)))

        triggers.sort(key=lambda x: x[1], reverse=True)
        return triggers

    def is_chat_container_visible(self, page_state: PageState) -> Tuple[bool, Optional[str]]:
        """
        Determines whether an open chat dialog or container is currently visible.
        """
        # 1. Check if page summary has conversational cues
        summary_lower = page_state.visible_text_summary.lower()
        if any(w in summary_lower for w in ["how can i assist", "virtual assistant", "type your message", "chat with us"]):
            return True, "Conversational text summary detected"

        # 2. Check for dialogs with chat titles
        for dialog_text in page_state.dialogs:
            d_lower = dialog_text.lower()
            if any(w in d_lower for w in ["chat", "assistant", "support", "help"]):
                return True, f"Dialog with chat indicator: '{dialog_text}'"

        # 3. Check for input with message-oriented placeholder
        for elem in page_state.interactive_elements:
            if elem.placeholder and any(w in elem.placeholder.lower() for w in ["type your message", "ask a question", "message...", "type here"]):
                return True, f"Chat input found with placeholder: '{elem.placeholder}'"

        return False, None
