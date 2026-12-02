from typing import List, Tuple
from backend.app.domain.models.navigation import PageState, UIElementCandidate


class ElementCandidateRanker:
    """
    ElementCandidateRanker ranks interactive elements based on semantic intent
    without depending on customer-specific CSS selectors or exact hardcoded strings.
    """

    # Semantic intent keyword associations (signals, not rigid matchers)
    SUPPORT_SIGNALS = ["support", "help", "contact", "assistant", "chat", "faq", "service", "guide"]
    CHAT_LAUNCHER_SIGNALS = ["chat", "assistant", "ask", "help", "bot", "talk", "message", "agent", "inquire"]
    LOGIN_USER_SIGNALS = ["email", "user", "login", "username", "account", "identifier"]
    LOGIN_SUBMIT_SIGNALS = ["sign in", "login", "log in", "continue", "submit", "next"]

    def rank_for_login(self, page_state: PageState) -> dict:
        """
        Identifies and ranks username/email input, password input, and submit button.
        """
        user_candidates: List[Tuple[UIElementCandidate, float]] = []
        pass_candidates: List[Tuple[UIElementCandidate, float]] = []
        submit_candidates: List[Tuple[UIElementCandidate, float]] = []

        for elem in page_state.interactive_elements:
            searchable = f"{elem.tag_name} {elem.accessible_name} {elem.text} {elem.placeholder or ''} {elem.input_type or ''}".lower()

            # Password field
            if elem.input_type == "password":
                pass_candidates.append((elem, 1.0))
            elif "password" in searchable:
                pass_candidates.append((elem, 0.8))

            # Username / Email field
            if elem.tag_name in ["input", "textarea"] and elem.input_type != "password":
                score = 0.0
                if elem.input_type == "email":
                    score = 0.95
                elif any(sig in searchable for sig in self.LOGIN_USER_SIGNALS):
                    score = 0.85
                elif elem.input_type == "text":
                    score = 0.5
                if score > 0:
                    user_candidates.append((elem, score))

            # Submit / Sign In button
            if elem.role in ["button", "input"] and elem.input_type in ["submit", "button", None]:
                score = 0.0
                if any(sig in searchable for sig in self.LOGIN_SUBMIT_SIGNALS):
                    score = 0.9
                elif elem.input_type == "submit":
                    score = 0.7
                if score > 0:
                    submit_candidates.append((elem, score))

        user_candidates.sort(key=lambda x: x[1], reverse=True)
        pass_candidates.sort(key=lambda x: x[1], reverse=True)
        submit_candidates.sort(key=lambda x: x[1], reverse=True)

        return {
            "username_field": user_candidates[0][0] if user_candidates else None,
            "password_field": pass_candidates[0][0] if pass_candidates else None,
            "submit_button": submit_candidates[0][0] if submit_candidates else None,
        }

    def rank_for_chat_launcher(self, page_state: PageState) -> List[Tuple[UIElementCandidate, float, str]]:
        """
        Ranks interactive elements that may launch or represent a conversational chatbot.
        Discovers variants like 'Chat', 'Ask Assistant', 'Need Help?', 'Support Desk', etc.
        """
        ranked: List[Tuple[UIElementCandidate, float, str]] = []

        for elem in page_state.interactive_elements:
            searchable = f"{elem.tag_name} {elem.role or ''} {elem.accessible_name} {elem.text} {elem.placeholder or ''}".lower()
            score = 0.0
            reasons = []

            # Check semantic signals
            for signal in self.CHAT_LAUNCHER_SIGNALS:
                if signal in searchable:
                    score += 0.35
                    reasons.append(f"Contains conversational signal '{signal}'")

            # Floating / corner positioning bonus
            if elem.bounding_box:
                bb = elem.bounding_box
                # Near bottom-right corner typical of modern chat widgets
                if bb["y"] > 300 and bb["x"] > 250:
                    score += 0.2
                    reasons.append("Located in typical widget region (bottom-right)")

            # Button or link role bonus
            if elem.role in ["button", "link"]:
                score += 0.15
                reasons.append(f"Interactive role '{elem.role}'")

            if score > 0.3:
                ranked.append((elem, min(score, 1.0), "; ".join(reasons)))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def rank_for_navigation(self, page_state: PageState, target_intent: str) -> List[Tuple[UIElementCandidate, float, str]]:
        """
        Ranks elements for general site navigation towards a goal (e.g. support, portal, records).
        """
        intent_lower = target_intent.lower()
        ranked: List[Tuple[UIElementCandidate, float, str]] = []

        for elem in page_state.interactive_elements:
            searchable = f"{elem.accessible_name} {elem.text}".lower()
            score = 0.0

            if intent_lower in searchable:
                score += 0.8
            elif any(word in searchable for word in intent_lower.split()):
                score += 0.5
            elif any(sig in searchable for sig in self.SUPPORT_SIGNALS):
                score += 0.4

            if score > 0:
                ranked.append((elem, min(score, 1.0), f"Matches navigation intent '{target_intent}'"))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked
