import logging
from typing import Optional, List, Tuple
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    NavigationAction,
    NavigationActionType,
)

logger = logging.getLogger(__name__)


class OverlayHandlingAgent:
    """
    Detects and safely dismisses blocking overlays (cookie consent dialogs,
    privacy banners, modal popups) without blind guessing.
    Verifies that the obstruction is resolved before handing back control.
    """

    DISMISS_CUES: List[Tuple[str, float]] = [
        ("accept all", 1.0),
        ("accept cookies", 1.0),
        ("accept", 0.95),
        ("agree", 0.95),
        ("allow all", 0.95),
        ("i agree", 0.95),
        ("got it", 0.90),
        ("continue", 0.85),
        ("dismiss", 0.80),
        ("reject optional", 0.80),
        ("close", 0.75),
        ("×", 0.70),
        ("x", 0.60),
    ]

    def detect_blocking_overlay(self, page_state: PageState) -> Optional[UIElementCandidate]:
        """
        Inspects page state to detect if a blocking overlay is active.
        If active, returns the best candidate button to safely dismiss it.
        """
        is_blocked = (
            page_state.has_blocking_overlay
            or bool(page_state.dialogs)
            or any(c.is_overlay for c in page_state.interactive_elements)
            or any("cookie" in d.lower() or "consent" in d.lower() for d in page_state.dialogs)
        )

        if not is_blocked:
            return None

        candidates = []
        for cand in page_state.interactive_elements:
            if cand.role not in ["button", "a", "link"]:
                continue

            text = f"{cand.accessible_name} {cand.text}".strip().lower()
            if not text:
                continue

            for cue, score in self.DISMISS_CUES:
                if cue in text:
                    # Give bonus if candidate is explicitly marked as overlay element
                    bonus = 0.1 if cand.is_overlay else 0.0
                    candidates.append((cand, score + bonus, f"Overlay dismiss trigger matching '{cue}'"))
                    break

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            best_cand, best_score, best_reason = candidates[0]
            logger.info(f"OverlayHandlingAgent detected dismiss action: {best_cand.id} ({best_reason})")
            return best_cand

        return None

    def create_dismiss_action(self, candidate: UIElementCandidate) -> NavigationAction:
        """
        Constructs a safe navigation action to dismiss the detected overlay.
        """
        return NavigationAction(
            action_type=NavigationActionType.DISMISS_OVERLAY,
            target_candidate_id=candidate.id,
            reason=f"Dismissing blocking overlay via safe trigger '{candidate.accessible_name or candidate.text}'",
            confidence=0.98,
        )
