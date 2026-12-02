from typing import Optional, List, Tuple
from backend.app.domain.models.navigation import (
    PageState,
    NavigationAction,
    NavigationActionType,
    ChatbotReadinessStatus,
)
from backend.app.application.navigation.candidate_ranker import ElementCandidateRanker


class NavigationRecoveryEngine:
    """
    NavigationRecoveryEngine handles semantic recovery when UI elements shift or change labels.
    If recovery fails, outputs NAVIGATION_RELEARN_REQUIRED rather than a false functional defect.
    """

    def __init__(self, ranker: Optional[ElementCandidateRanker] = None, max_attempts: int = 3):
        self.ranker = ranker or ElementCandidateRanker()
        self.max_attempts = max_attempts
        self.attempt_count = 0

    def attempt_recovery(
        self,
        current_state: PageState,
        failed_action: NavigationAction,
        intended_goal: str,
    ) -> Tuple[Optional[NavigationAction], ChatbotReadinessStatus, str]:
        """
        Attempts to recover navigation by searching for semantic equivalents or secondary candidates.
        """
        self.attempt_count += 1
        if self.attempt_count > self.max_attempts:
            return (
                None,
                ChatbotReadinessStatus.NAVIGATION_RELEARN_REQUIRED,
                f"Navigation recovery exceeded maximum attempts ({self.max_attempts}) for goal '{intended_goal}'."
            )

        # 1. If trying to reach/launch chat and previous candidate failed
        if "chat" in intended_goal.lower() or "support" in intended_goal.lower():
            # Re-rank candidates using broad conversational signals
            candidates = self.ranker.rank_for_chat_launcher(current_state)

            # Filter out the candidate that just failed if it was specified
            valid_alternatives = [
                (c, score, reason)
                for c, score, reason in candidates
                if c.id != failed_action.target_candidate_id
            ]

            if valid_alternatives:
                best_cand, score, reason = valid_alternatives[0]
                action = NavigationAction(
                    action_type=NavigationActionType.CLICK,
                    target_candidate_id=best_cand.id,
                    reason=f"Recovery: Selected alternative candidate '{best_cand.text or best_cand.accessible_name}' ({reason})",
                    confidence=score,
                )
                return action, ChatbotReadinessStatus.CHATBOT_CANDIDATE, f"Recovered using alternative candidate {best_cand.id}"

            # Secondary recovery: look for a general support/help navigation link
            nav_candidates = self.ranker.rank_for_navigation(current_state, "Support")
            if nav_candidates:
                best_nav, score, reason = nav_candidates[0]
                action = NavigationAction(
                    action_type=NavigationActionType.CLICK,
                    target_candidate_id=best_nav.id,
                    reason=f"Recovery: Navigating to Support section via '{best_nav.text}'",
                    confidence=score,
                )
                return action, ChatbotReadinessStatus.CHATBOT_CANDIDATE, f"Recovered via support navigation {best_nav.id}"

        return (
            None,
            ChatbotReadinessStatus.NAVIGATION_RELEARN_REQUIRED,
            f"No viable semantic recovery path found on screen '{current_state.url}' for goal '{intended_goal}'."
        )
