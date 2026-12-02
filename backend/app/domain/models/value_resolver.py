"""
ValueResolver — Milestone 13 Phase 9B Test-Data Fidelity.

Deterministic, type-preserving equivalence generator, action validator,
and ambiguity-safe disclosure tracker for autonomous QA testing.

Core principles:
1. The canonical fixture value is always authoritative.
2. Only deterministic, type-preserving representations may be generated.
3. Silent test-data substitution or semantic guessing (e.g., substring matching)
   is strictly prohibited unless explicit aliases are supplied in fixture metadata.
4. Country codes must NEVER be invented for phone numbers unless explicitly provided.
5. Invalid LLM actions must be rejected, structured feedback provided, and the LLM
   prompted to re-reason rather than silently rewritten.
6. If a rigid menu cannot fulfill canonical test data, execution halts with
   StopCondition.BLOCKED and reason prefixed with 'UNSUPPORTED_TEST_DATA: ...'.
"""

import datetime
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field


class ValidationResult(BaseModel):
    """Result of validating an action value against canonical test-data candidates."""
    is_valid: bool
    canonical_value: Any
    proposed_value: str
    field_key: Optional[str] = None
    valid_candidates: List[str] = Field(default_factory=list)
    reason: Optional[str] = None
    matched_field_keys: List[str] = Field(default_factory=list)
    field_values: Dict[str, str] = Field(default_factory=dict)


class ValueResolver:
    """Deterministic, domain-agnostic value resolver and action validator."""

    WEEKDAY_NAMES: List[str] = [
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
    ]

    NUM_WORDS: Dict[int, str] = {
        0: "zero", 1: "one", 2: "two", 3: "three", 4: "four",
        5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
        10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
        15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
        19: "nineteen", 20: "twenty",
    }

    # -----------------------------------------------------------------------
    # Type Detection Helpers
    # -----------------------------------------------------------------------

    @classmethod
    def is_iso_date(cls, val: Any) -> bool:
        """Check if value is an ISO date string (YYYY-MM-DD)."""
        if not isinstance(val, str):
            return False
        val_str = val.strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", val_str):
            return False
        try:
            datetime.date.fromisoformat(val_str)
            return True
        except ValueError:
            return False

    @classmethod
    def is_phone_number(cls, val: Any) -> bool:
        """Check if value looks like a phone number (7-15 digits, optional standard formatting)."""
        if not isinstance(val, str):
            return False
        val_str = val.strip()
        if cls.is_iso_date(val_str):
            return False
        digits = re.sub(r"\D", "", val_str)
        if not (7 <= len(digits) <= 15):
            return False
        return bool(re.match(r"^\+?[\d\s\-\(\)\.]+$", val_str))

    @classmethod
    def is_numeric_scalar(cls, val: Any) -> bool:
        """Check if value is an integer or string representing an integer."""
        if isinstance(val, bool):
            return False
        if isinstance(val, int):
            return True
        if isinstance(val, str) and val.strip().isdigit():
            return True
        return False

    @classmethod
    def is_boolean(cls, val: Any) -> bool:
        """Check if value is a boolean or boolean-like string."""
        if isinstance(val, bool):
            return True
        if isinstance(val, str) and val.strip().lower() in ("true", "false", "yes", "no"):
            return True
        return False

    # -----------------------------------------------------------------------
    # Deterministic Equivalence Candidate Generation
    # -----------------------------------------------------------------------

    @classmethod
    def get_deterministic_candidates(
        cls,
        canonical_value: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """
        Generate only deterministic, type-preserving string representations.

        Never invents semantic equivalents, substrings, or unsupplied country codes.
        Explicit aliases are included ONLY if present in `metadata['aliases']`.
        """
        metadata = metadata or {}
        explicit_aliases: List[str] = metadata.get("aliases", [])

        candidates: List[str] = []

        # 1. ISO Date (YYYY-MM-DD)
        if cls.is_iso_date(canonical_value):
            val_str = str(canonical_value).strip()
            dt = datetime.date.fromisoformat(val_str)
            weekday_full = dt.strftime("%A")
            weekday_short = dt.strftime("%a")

            candidates.extend([
                val_str,
                weekday_full,
                weekday_short,
                dt.strftime("%B %d, %Y"),
                dt.strftime("%b %d, %Y"),
                dt.strftime("%d %B %Y"),
                dt.strftime("%d %b %Y"),
                dt.strftime("%m/%d/%Y"),
                f"{dt.month}/{dt.day}/{dt.year}",
                dt.strftime("%d/%m/%Y"),
                f"{dt.day}/{dt.month}/{dt.year}",
            ])

        # 2. Phone Number (digits must be strictly preserved)
        elif cls.is_phone_number(canonical_value):
            val_str = str(canonical_value).strip()
            has_explicit_country_code = val_str.startswith("+")
            country_code_meta = metadata.get("country_code")

            digits = re.sub(r"\D", "", val_str)

            if len(digits) == 10 and not has_explicit_country_code and not country_code_meta:
                candidates.extend([
                    digits,
                    f"({digits[:3]}) {digits[3:6]}-{digits[6:]}",
                    f"{digits[:3]}-{digits[3:6]}-{digits[6:]}",
                    f"{digits[:3]} {digits[3:6]} {digits[6:]}",
                    f"{digits[:3]}.{digits[3:6]}.{digits[6:]}",
                ])
            elif has_explicit_country_code or country_code_meta:
                cc = country_code_meta if country_code_meta else ("+" + digits[:len(digits)-10])
                sub_digits = digits[len(digits)-10:]
                candidates.extend([
                    f"{cc}{sub_digits}",
                    f"{cc} ({sub_digits[:3]}) {sub_digits[3:6]}-{sub_digits[6:]}",
                    f"{cc}-{sub_digits[:3]}-{sub_digits[3:6]}-{sub_digits[6:]}",
                    f"{cc} {sub_digits[:3]} {sub_digits[3:6]} {sub_digits[6:]}",
                ])
            else:
                candidates.append(val_str)

        # 3. Numeric Scalar (0-20 to word, string digits)
        elif cls.is_numeric_scalar(canonical_value):
            num = int(canonical_value)
            candidates.append(str(num))
            if num in cls.NUM_WORDS:
                candidates.append(cls.NUM_WORDS[num])

        # 4. Boolean (true/yes, false/no)
        elif cls.is_boolean(canonical_value):
            val_bool = (
                canonical_value is True
                or str(canonical_value).strip().lower() in ("true", "yes")
            )
            if val_bool:
                candidates.extend(["true", "yes"])
            else:
                candidates.extend(["false", "no"])

        # 5. Generic string / domain value
        else:
            candidates.append(str(canonical_value).strip())

        # Include explicit fixture aliases if configured
        for alias in explicit_aliases:
            alias_s = str(alias).strip()
            if alias_s and alias_s not in candidates:
                candidates.append(alias_s)

        # Deduplicate while preserving order
        seen: Set[str] = set()
        unique_candidates: List[str] = []
        for c in candidates:
            c_norm = c.strip()
            c_key = c_norm.lower()
            if c_key not in seen:
                seen.add(c_key)
                unique_candidates.append(c_norm)

        return unique_candidates

    # -----------------------------------------------------------------------
    # Deterministic Pre-Execution Action Validation
    # -----------------------------------------------------------------------

    @classmethod
    def validate_action_value(
        cls,
        canonical_value: Any,
        proposed_value: str,
        metadata: Optional[Dict[str, Any]] = None,
        field_key: Optional[str] = None,
    ) -> ValidationResult:
        """
        Validate whether `proposed_value` matches any deterministic candidate.

        Returns ValidationResult with is_valid=True/False.
        """
        candidates = cls.get_deterministic_candidates(canonical_value, metadata)
        cand_lower_map = {c.strip().lower(): c for c in candidates}

        proposed_clean = (proposed_value or "").strip()
        proposed_lower = proposed_clean.lower()

        if proposed_lower in cand_lower_map:
            return ValidationResult(
                is_valid=True,
                canonical_value=canonical_value,
                proposed_value=proposed_clean,
                field_key=field_key,
                valid_candidates=candidates,
                reason=None,
            )

        reason = (
            f"UNAUTHORIZED_TEST_DATA: Proposed value '{proposed_clean}' is not an authorized "
            f"deterministic equivalent for canonical '{canonical_value}'"
            + (f" (field '{field_key}')" if field_key else "")
            + "."
        )
        if cls.is_iso_date(canonical_value):
            dt = datetime.date.fromisoformat(str(canonical_value).strip())
            canonical_weekday = dt.strftime("%A")
            if proposed_lower in cls.WEEKDAY_NAMES:
                reason = (
                    f"UNAUTHORIZED_TEST_DATA: Proposed weekday '{proposed_clean}' does not match canonical date "
                    f"'{canonical_value}' (which is {canonical_weekday})."
                )

        return ValidationResult(
            is_valid=False,
            canonical_value=canonical_value,
            proposed_value=proposed_clean,
            field_key=field_key,
            valid_candidates=candidates,
            reason=reason,
        )

    # -----------------------------------------------------------------------
    # Rigid Menu Options Compatibility
    # -----------------------------------------------------------------------

    @classmethod
    def find_matching_menu_option(
        cls,
        canonical_value: Any,
        menu_options: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Check if any option in `menu_options` matches a valid deterministic candidate.

        Returns the exact matching menu option string, or None if none match.
        """
        candidates = cls.get_deterministic_candidates(canonical_value, metadata)
        cand_lower_set = {c.strip().lower() for c in candidates}

        for opt in menu_options:
            opt_clean = opt.strip()
            if opt_clean.lower() in cand_lower_set:
                return opt_clean
        return None

    # -----------------------------------------------------------------------
    # Ambiguity-Safe Disclosure Tracking in Text
    # -----------------------------------------------------------------------

    @classmethod
    def is_disclosed_in_text(
        cls,
        canonical_value: Any,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Ambiguity-safe check whether canonical value was disclosed in `text`.

        Rules:
        - Token-boundary matching (\b...\b).
        - Numeric age/scalar does NOT match times (e.g., '7 PM' does not match 7).
        - Date values do NOT match isolated day numbers (e.g., '29' does not match '2026-09-29').
        - Returns (is_disclosed, matched_representation).
        """
        if not text or not canonical_value:
            return False, None

        text_clean = text.strip()
        text_lower = text_clean.lower()

        # 1. ISO Date Guard
        if cls.is_iso_date(canonical_value):
            candidates = cls.get_deterministic_candidates(canonical_value, metadata)
            for cand in candidates:
                cand_lower = cand.lower()
                pattern = r"\b" + re.escape(cand_lower) + r"\b"
                if re.search(pattern, text_lower):
                    return True, cand
            return False, None

        # 2. Numeric Scalar Guard (e.g. child_age = 7)
        if cls.is_numeric_scalar(canonical_value):
            num = int(canonical_value)
            candidates = cls.get_deterministic_candidates(canonical_value, metadata)
            time_suffix = r"(?!\s*(?:am|pm|a\.m\.|p\.m\.|:\d{2}|\s*o\'?clock))"
            for cand in candidates:
                cand_lower = cand.lower()
                pattern = r"\b" + re.escape(cand_lower) + r"\b" + time_suffix
                if re.search(pattern, text_lower):
                    return True, cand
            return False, None

        # 3. Phone Number Guard
        if cls.is_phone_number(canonical_value):
            val_str = str(canonical_value).strip()
            digits = re.sub(r"\D", "", val_str)
            text_digits = re.sub(r"\D", "", text)
            if digits and digits in text_digits:
                return True, val_str
            candidates = cls.get_deterministic_candidates(canonical_value, metadata)
            for cand in candidates:
                if cand.lower() in text_lower:
                    return True, cand
            return False, None

        # 4. Boolean Guard
        if cls.is_boolean(canonical_value):
            candidates = cls.get_deterministic_candidates(canonical_value, metadata)
            for cand in candidates:
                pattern = r"\b" + re.escape(cand.lower()) + r"\b"
                if re.search(pattern, text_lower):
                    return True, cand
            return False, None

        # 5. General String (boundary match)
        val_str = str(canonical_value).strip()
        candidates = cls.get_deterministic_candidates(canonical_value, metadata)
        for cand in candidates:
            pattern = r"\b" + re.escape(cand.lower()) + r"\b"
            if re.search(pattern, text_lower):
                return True, cand

        return False, None

    # -----------------------------------------------------------------------
    # Prompt Formatting with Deterministic Candidates
    # -----------------------------------------------------------------------

    @classmethod
    def format_for_prompt(
        cls,
        test_data: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Format test data for the LLM prompt, highlighting canonical values and valid equivalents.
        """
        if not test_data:
            return "Test Data: None provided (act autonomously)\n"

        lines = [
            "Test Data available (use these values when the chatbot asks for them; do NOT invent substitute values):",
            f"{json.dumps(test_data)}",
            "Canonical test values with valid equivalents:",
        ]
        for key, val in test_data.items():
            meta = (metadata or {}).get(key, {})
            candidates = cls.get_deterministic_candidates(val, meta)
            equivs = [c for c in candidates if c != str(val)]
            equiv_str = f" (valid equivalents: {', '.join(repr(e) for e in equivs)})" if equivs else ""
            lines.append(f"  - {key}: {repr(val)}{equiv_str}")

        lines.append(
            "- When the chatbot presents a menu or options, you MUST choose the option that matches "
            "the test data or one of its valid equivalents. NEVER select a conflicting option."
        )
        return "\n".join(lines) + "\n"
