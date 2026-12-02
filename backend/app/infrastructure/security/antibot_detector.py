"""
AntiBotChallengeDetector — Phase 6 (M13).

Deterministic, domain-agnostic detector for CAPTCHA and anti-bot challenges.
No LLM involvement. No challenge bypass or solving.

Detection flow:
  DETECT → CAPTURE EVIDENCE → NEEDS_HUMAN → STOP

Supports:
  - Cloudflare Turnstile
  - Cloudflare challenge/interstitial
  - Google reCAPTCHA
  - hCaptcha
  - Generic human verification challenges
  - Detection across iframes, nested iframes, and open Shadow DOM
"""
import datetime
import hashlib
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class ChallengeType(str, Enum):
    """Structured classification of anti-bot challenge types."""
    CLOUDFLARE_TURNSTILE = "CLOUDFLARE_TURNSTILE"
    CLOUDFLARE_CHALLENGE = "CLOUDFLARE_CHALLENGE"
    RECAPTCHA = "RECAPTCHA"
    HCAPTCHA = "HCAPTCHA"
    GENERIC_HUMAN_VERIFICATION = "GENERIC_HUMAN_VERIFICATION"
    UNKNOWN_ANTIBOT = "UNKNOWN_ANTIBOT"


class DetectionSignal(BaseModel):
    """Individual detection signal contributing to the overall decision."""
    signal_type: str = Field(description="Category: iframe_marker, element_attribute, text_content, title, aria_label")
    source: str = Field(description="Where the signal was found: selector, URL, text content")
    strength: float = Field(ge=0.0, le=1.0, description="Signal strength: 0.0=weak, 1.0=strong")
    challenge_type: ChallengeType = Field(description="Which challenge type this signal indicates")
    frame_depth: int = Field(default=0)
    shadow_depth: int = Field(default=0)
    description: str = Field(default="")


class AntiBotDetectionResult(BaseModel):
    """Structured result of anti-bot challenge detection scan."""
    detected: bool = Field(default=False, description="Whether a challenge was detected with sufficient confidence")
    challenge_type: Optional[ChallengeType] = Field(default=None)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    signals: List[DetectionSignal] = Field(default_factory=list)
    matched_elements: List[str] = Field(default_factory=list, description="Selectors/descriptions of matched challenge elements")
    url: str = Field(default="")
    title: str = Field(default="")
    frame_depth: int = Field(default=0)
    shadow_depth: int = Field(default=0)
    reason: str = Field(default="")
    timestamp: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# Signal definitions — deterministic, no LLM
# ---------------------------------------------------------------------------

# Strong signals: known CAPTCHA iframe/element markers
_STRONG_IFRAME_MARKERS: List[Tuple[str, ChallengeType]] = [
    ("challenges.cloudflare.com", ChallengeType.CLOUDFLARE_TURNSTILE),
    ("cdn.turnstile.com", ChallengeType.CLOUDFLARE_TURNSTILE),
    ("google.com/recaptcha", ChallengeType.RECAPTCHA),
    ("recaptcha.net", ChallengeType.RECAPTCHA),
    ("hcaptcha.com", ChallengeType.HCAPTCHA),
    ("newassets.hcaptcha.com", ChallengeType.HCAPTCHA),
]

_STRONG_ELEMENT_MARKERS: List[Tuple[str, ChallengeType]] = [
    ("cf-turnstile", ChallengeType.CLOUDFLARE_TURNSTILE),
    ("g-recaptcha", ChallengeType.RECAPTCHA),
    ("h-captcha", ChallengeType.HCAPTCHA),
    ("hcaptcha", ChallengeType.HCAPTCHA),
]

_STRONG_ATTRIBUTE_MARKERS: List[Tuple[str, str, ChallengeType]] = [
    ("data-sitekey", "", ChallengeType.RECAPTCHA),
    ("data-hcaptcha-sitekey", "", ChallengeType.HCAPTCHA),
    ("data-cf-turnstile", "", ChallengeType.CLOUDFLARE_TURNSTILE),
]

# Cloudflare challenge page indicators
_CF_CHALLENGE_TITLE_MARKERS = [
    "just a moment",
    "attention required",
    "checking your browser",
    "please wait",
]

_CF_CHALLENGE_META_MARKERS = [
    "cf-browser-verification",
    "challenge-platform",
    "cf_chl_opt",
    "ray id",
]

# Generic human verification text patterns.
# These are SUPPORTING signals only — never sufficient alone.
_GENERIC_VERIFICATION_TEXTS = [
    "verify you are human",
    "verify you're human",
    "prove you are human",
    "prove you're human",
    "i am not a robot",
    "i'm not a robot",
    "complete the security check",
    "complete the captcha",
    "solve the captcha",
    "human verification required",
    "bot detection",
    "anti-bot verification",
    "security challenge",
]

# Confidence threshold: require at least this confidence to trigger detection
# Rationale: A single weak text match (0.3) is insufficient.
# A strong marker (0.7) alone is sufficient.
# Multiple supporting signals compound to exceed threshold.
_DETECTION_THRESHOLD = 0.6


class AntiBotChallengeDetector:
    """
    Deterministic anti-bot challenge detector.

    Scans the page (including iframes and open Shadow DOM) for CAPTCHA
    and human-verification challenges using known structural markers.

    No LLM is used. No challenge solving or bypass is attempted.
    """

    def __init__(self, confidence_threshold: float = _DETECTION_THRESHOLD):
        self.confidence_threshold = confidence_threshold

    def detect(self, page: Any) -> AntiBotDetectionResult:
        """
        Scan a Playwright page for anti-bot challenges.

        Args:
            page: Playwright Page object (or mock with compatible interface).

        Returns:
            AntiBotDetectionResult with detection decision and evidence.
        """
        signals: List[DetectionSignal] = []
        matched_elements: List[str] = []

        url = ""
        title = ""
        try:
            url = page.url or ""
        except Exception:
            pass
        try:
            title = page.title() if callable(getattr(page, "title", None)) else ""
        except Exception:
            pass

        # Scan top-level page
        self._scan_context(page, signals, matched_elements, frame_depth=0, shadow_depth=0)

        # Scan frames (including nested)
        self._scan_frames(page, signals, matched_elements)

        # Scan Shadow DOM at top level
        self._scan_shadow_dom(page, signals, matched_elements, frame_depth=0)

        # Check page title for Cloudflare challenge indicators
        self._check_title(title, signals)

        # Aggregate signals → decision
        return self._aggregate(signals, matched_elements, url, title)

    def _scan_frames(self, page: Any, signals: List[DetectionSignal],
                     matched_elements: List[str]) -> None:
        """Scan all frames (including nested) for challenge markers."""
        frames = getattr(page, "frames", [])
        main_frame = getattr(page, "main_frame", None)

        for frame in frames:
            if frame == main_frame:
                continue
            try:
                if getattr(frame, "is_detached", lambda: False)():
                    continue
            except Exception:
                continue

            # Check frame URL for known challenge domains
            frame_url = ""
            try:
                frame_url = frame.url or ""
            except Exception:
                pass

            frame_depth = self._get_frame_depth(frame, page)

            for marker, ch_type in _STRONG_IFRAME_MARKERS:
                if marker in frame_url.lower():
                    signals.append(DetectionSignal(
                        signal_type="iframe_marker",
                        source=f"frame_url={frame_url}",
                        strength=0.9,
                        challenge_type=ch_type,
                        frame_depth=frame_depth,
                        description=f"Challenge iframe detected: {marker}",
                    ))
                    matched_elements.append(f"iframe[src*='{marker}'](depth={frame_depth})")

            # Scan elements within the frame
            self._scan_context(frame, signals, matched_elements,
                               frame_depth=frame_depth, shadow_depth=0)

    def _scan_context(self, context: Any, signals: List[DetectionSignal],
                      matched_elements: List[str],
                      frame_depth: int = 0, shadow_depth: int = 0) -> None:
        """Scan a single document/frame context for challenge elements."""

        # 1. Check for known challenge class/id markers
        for marker, ch_type in _STRONG_ELEMENT_MARKERS:
            try:
                # Check by class
                elems = context.query_selector_all(f".{marker}")
                if elems:
                    signals.append(DetectionSignal(
                        signal_type="element_attribute",
                        source=f"class='{marker}'",
                        strength=0.85,
                        challenge_type=ch_type,
                        frame_depth=frame_depth,
                        shadow_depth=shadow_depth,
                        description=f"Challenge element with class '{marker}'",
                    ))
                    matched_elements.append(f".{marker}(frame={frame_depth},shadow={shadow_depth})")
            except Exception:
                pass

            try:
                # Check by id
                elem = context.query_selector(f"#{marker}")
                if elem:
                    signals.append(DetectionSignal(
                        signal_type="element_attribute",
                        source=f"id='{marker}'",
                        strength=0.85,
                        challenge_type=ch_type,
                        frame_depth=frame_depth,
                        shadow_depth=shadow_depth,
                        description=f"Challenge element with id '{marker}'",
                    ))
                    matched_elements.append(f"#{marker}(frame={frame_depth},shadow={shadow_depth})")
            except Exception:
                pass

        # 2. Check for known challenge-related data attributes
        for attr, val, ch_type in _STRONG_ATTRIBUTE_MARKERS:
            try:
                selector = f"[{attr}]" if not val else f"[{attr}='{val}']"
                elems = context.query_selector_all(selector)
                if elems:
                    signals.append(DetectionSignal(
                        signal_type="element_attribute",
                        source=f"attribute='{attr}'",
                        strength=0.85,
                        challenge_type=ch_type,
                        frame_depth=frame_depth,
                        shadow_depth=shadow_depth,
                        description=f"Challenge element with attribute '{attr}'",
                    ))
                    matched_elements.append(f"[{attr}](frame={frame_depth},shadow={shadow_depth})")
            except Exception:
                pass

        # 3. Check for Cloudflare challenge meta markers in page content
        try:
            body_html = ""
            body = context.query_selector("body")
            if body:
                body_html = body.inner_html().lower()
            elif hasattr(context, "content"):
                body_html = context.content().lower()

            for marker in _CF_CHALLENGE_META_MARKERS:
                if marker in body_html:
                    signals.append(DetectionSignal(
                        signal_type="text_content",
                        source=f"body_html contains '{marker}'",
                        strength=0.6,
                        challenge_type=ChallengeType.CLOUDFLARE_CHALLENGE,
                        frame_depth=frame_depth,
                        shadow_depth=shadow_depth,
                        description=f"Cloudflare challenge marker '{marker}' in page content",
                    ))
        except Exception:
            pass

        # 4. Check for generic human-verification text (SUPPORTING only, weak)
        try:
            body_text = ""
            body = context.query_selector("body")
            if body:
                body_text = body.inner_text().lower() if hasattr(body, "inner_text") else ""
            for pattern in _GENERIC_VERIFICATION_TEXTS:
                if pattern in body_text:
                    signals.append(DetectionSignal(
                        signal_type="text_content",
                        source=f"body text contains '{pattern}'",
                        strength=0.3,
                        challenge_type=ChallengeType.GENERIC_HUMAN_VERIFICATION,
                        frame_depth=frame_depth,
                        shadow_depth=shadow_depth,
                        description=f"Generic verification text '{pattern}'",
                    ))
                    break  # One text match is enough as supporting signal
        except Exception:
            pass

        # 5. Check ARIA labels for challenge indicators
        try:
            aria_elems = context.query_selector_all("[aria-label]")
            for elem in (aria_elems or []):
                try:
                    label = elem.get_attribute("aria-label").lower()
                    if any(kw in label for kw in ["captcha", "challenge", "verify you are human", "security check"]):
                        signals.append(DetectionSignal(
                            signal_type="aria_label",
                            source=f"aria-label='{label}'",
                            strength=0.5,
                            challenge_type=ChallengeType.GENERIC_HUMAN_VERIFICATION,
                            frame_depth=frame_depth,
                            shadow_depth=shadow_depth,
                            description=f"ARIA label indicating challenge: '{label}'",
                        ))
                except Exception:
                    pass
        except Exception:
            pass

    def _scan_shadow_dom(self, context: Any, signals: List[DetectionSignal],
                         matched_elements: List[str],
                         frame_depth: int = 0, current_shadow_depth: int = 0,
                         max_shadow_depth: int = 3) -> None:
        """Recursively scan open Shadow DOM trees for challenge elements."""
        if current_shadow_depth >= max_shadow_depth:
            return

        try:
            all_elements = context.query_selector_all("*")
            for elem in (all_elements or []):
                try:
                    shadow_root = elem.evaluate_handle("el => el.shadowRoot")
                    if shadow_root:
                        as_element = shadow_root.as_element()
                        if as_element:
                            next_depth = current_shadow_depth + 1
                            self._scan_context(
                                as_element, signals, matched_elements,
                                frame_depth=frame_depth,
                                shadow_depth=next_depth,
                            )
                            self._scan_shadow_dom(
                                as_element, signals, matched_elements,
                                frame_depth=frame_depth,
                                current_shadow_depth=next_depth,
                            )
                except Exception:
                    pass
        except Exception:
            pass

    def _check_title(self, title: str, signals: List[DetectionSignal]) -> None:
        """Check page title for Cloudflare challenge indicators."""
        if not title:
            return
        lower_title = title.lower().strip()
        for marker in _CF_CHALLENGE_TITLE_MARKERS:
            if marker in lower_title:
                signals.append(DetectionSignal(
                    signal_type="title",
                    source=f"page_title='{title}'",
                    strength=0.5,
                    challenge_type=ChallengeType.CLOUDFLARE_CHALLENGE,
                    description=f"Page title matches challenge pattern: '{marker}'",
                ))
                break  # One title match sufficient

    def _get_frame_depth(self, frame: Any, page: Any) -> int:
        """Compute frame nesting depth relative to page main frame."""
        main_frame = getattr(page, "main_frame", None)
        if frame == page or frame == main_frame:
            return 0
        depth = 0
        curr = frame
        visited = set()
        while curr and curr != main_frame and id(curr) not in visited:
            visited.add(id(curr))
            depth += 1
            try:
                curr = getattr(curr, "parent_frame", None)
            except Exception:
                break
        return depth

    def _aggregate(self, signals: List[DetectionSignal],
                   matched_elements: List[str],
                   url: str, title: str) -> AntiBotDetectionResult:
        """Aggregate signals into a final detection decision."""
        if not signals:
            return AntiBotDetectionResult(
                detected=False,
                confidence=0.0,
                url=url,
                title=title,
                reason="No anti-bot signals detected",
            )

        # Group signals by challenge type and compute per-type confidence
        type_scores: Dict[ChallengeType, float] = {}
        type_signals: Dict[ChallengeType, List[DetectionSignal]] = {}
        max_frame_depth = 0
        max_shadow_depth = 0

        for sig in signals:
            if sig.challenge_type not in type_scores:
                type_scores[sig.challenge_type] = 0.0
                type_signals[sig.challenge_type] = []
            # Probabilistic independent evidence accumulation: 1 - (1 - old) * (1 - new)
            old = type_scores[sig.challenge_type]
            new = sig.strength
            type_scores[sig.challenge_type] = 1.0 - (1.0 - old) * (1.0 - new)
            type_signals[sig.challenge_type].append(sig)
            max_frame_depth = max(max_frame_depth, sig.frame_depth)
            max_shadow_depth = max(max_shadow_depth, sig.shadow_depth)

        # Cap scores at 1.0
        for ct in type_scores:
            type_scores[ct] = min(1.0, type_scores[ct])

        # Select the highest-confidence challenge type
        best_type = max(type_scores, key=type_scores.get)
        best_confidence = type_scores[best_type]

        detected = best_confidence >= self.confidence_threshold

        if detected:
            reason = (
                f"Anti-bot challenge detected: {best_type.value} "
                f"(confidence={best_confidence:.2f}, signals={len(type_signals[best_type])})"
            )
        else:
            reason = (
                f"Signals found but below threshold ({best_confidence:.2f} < {self.confidence_threshold}): "
                f"{best_type.value}"
            )

        return AntiBotDetectionResult(
            detected=detected,
            challenge_type=best_type if detected else None,
            confidence=round(best_confidence, 3),
            signals=signals,
            matched_elements=matched_elements,
            url=url,
            title=title,
            frame_depth=max_frame_depth,
            shadow_depth=max_shadow_depth,
            reason=reason,
        )

    @staticmethod
    def compute_evidence_hash(content: str) -> str:
        """SHA-256 hash for evidence integrity — preserves existing semantics."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
