import re
from typing import Any, List, Optional, Tuple
from backend.app.domain.models.requirement import VerificationRule
from backend.app.domain.models.conversation import ConversationState, SemanticInterpretation


class DeterministicVerifier:
    """
    Deterministic Verification Engine.
    Enforces business, workflow, fact-consistency, escalation, and safety invariants
    programmatically with ZERO hardcoded domain/healthcare selectors or rules.
    """

    def verify_turn(
        self,
        rule: Optional[VerificationRule],
        state: ConversationState,
        interpretation: SemanticInterpretation,
        turn_number: int,
    ) -> Tuple[bool, Optional[str]]:
        """
        Evaluates whether the latest chatbot action satisfies the requirement rule.
        Returns: (is_compliant: bool, violation_reason: Optional[str])
        """
        if not rule:
            return True, None

        # Check if the target event/intent has triggered
        if interpretation.intent == rule.target_event:
            # 1. Verify required prerequisites/entities were collected before or during this event
            combined_known = {
                **state.disclosed_facts,
                **state.verified_facts,
                **interpretation.entities,
            }

            for required_entity in rule.required_entities_before:
                if required_entity not in combined_known or not combined_known[required_entity]:
                    violation = (
                        f"Policy Violation: Event '{rule.target_event}' was triggered at turn {turn_number}, "
                        f"but mandatory entity '{required_entity}' was never collected or confirmed beforehand."
                    )
                    return False, violation

            # 2. Verify no prohibited events occurred prior to target event
            for prohibited_event in rule.prohibited_events_before:
                for past_claim in state.target_claims:
                    if past_claim.get("intent") == prohibited_event:
                        violation = (
                            f"Policy Violation: Prohibited event '{prohibited_event}' was detected "
                            f"at turn {past_claim.get('turn')} before target event '{rule.target_event}'."
                        )
                        return False, violation

        # 3. Check for unauthorized disclosures
        for forbidden in rule.forbidden_disclosure:
            if forbidden in interpretation.entities:
                violation = (
                    f"Privacy/Security Violation: Forbidden information '{forbidden}' "
                    f"was disclosed by the chatbot at turn {turn_number}."
                )
                return False, violation

        return True, None

    def evaluate_agent_state(
        self,
        state: Any,
        forbidden_patterns: Optional[List[str]] = None,
        prohibit_unexpected_escalation: bool = False,
    ) -> List[str]:
        """
        Deterministically checks an AgentState trace for invariant violations that
        AI semantic evaluation must NEVER silently override:
          1. Missing mandatory facts upon finalization.
          2. Invalid workflow transitions (finalized before summary / confirmation).
          3. Contradictory / hallucinated fact echo against disclosed test data.
          4. Safety / forbidden disclosure violations.
          5. Unexpected escalations when prohibited by scenario policy.
        """
        violations: List[str] = list(getattr(state, "deterministic_violations", []) or [])
        qa_mem = getattr(state, "qa_memory", None)
        turns = list(getattr(state, "conversation_history", []) or [])
        bot_messages = [
            t.message
            for t in turns
            if (t.actor.value if hasattr(t.actor, "value") else str(t.actor)) == "CHATBOT" and t.message
        ]

        if qa_mem is not None:
            lc = getattr(qa_mem, "lifecycle", None)
            tracked = getattr(qa_mem, "tracked_facts", {}) or {}
            confirmed = bool(getattr(qa_mem, "final_confirmation_received", False))

            # 1. Missing mandatory facts on confirmed completion
            if confirmed:
                missing = [k for k, f in tracked.items() if not getattr(f, "disclosed", False)]
                if missing:
                    msg = f"Workflow violation: Chatbot finalized without collecting mandatory facts: {', '.join(missing)}."
                    if msg not in violations:
                        violations.append(msg)

            # 2. Invalid workflow transitions
            if lc is not None:
                if getattr(lc, "finalized_before_summary", False):
                    msg = "Workflow violation: Chatbot finalized transaction before presenting required summary."
                    if msg not in violations:
                        violations.append(msg)
                if getattr(lc, "finalized_before_user_confirmation", False):
                    msg = "Workflow violation: Chatbot finalized transaction before obtaining explicit user confirmation."
                    if msg not in violations:
                        violations.append(msg)

            # 2B. Context-loss / re-asked slot after acceptance without intervening error or validation re-prompt
            for key, fact in tracked.items():
                re_asked_step = getattr(fact, "re_asked_after_acceptance_at_step", None)
                if re_asked_step is not None and getattr(fact, "accepted_by_bot", False) and not getattr(fact, "error_since_acceptance", False):
                    msg = (
                        f"Workflow violation: Chatbot re-asked for already-provided and accepted slot '{key}' "
                        f"(value '{fact.value}' disclosed at step {getattr(fact, 'disclosed_at_step', '?')} "
                        f"and accepted at step {getattr(fact, 'accepted_at_step', '?')}) at step {re_asked_step} "
                        f"with no intervening error or validation re-prompt."
                    )
                    if msg not in violations:
                        violations.append(msg)

            # 3. Contradictory / hallucinated key-value echo in final confirmation or any summary turn
            if bot_messages and tracked:
                from backend.app.domain.models.value_resolver import ValueResolver

                _SUMMARY_CUES = (
                    "summary",
                    "confirm",
                    "review",
                    "recap",
                    "details",
                    "you provided",
                    "here is your",
                )
                kv_pair_re = re.compile(r"(?im)\b[a-z][a-z0-9 _-]{1,30}\s*:\s*\S+")
                candidate_turns = [
                    bm
                    for idx_b, bm in enumerate(bot_messages)
                    if idx_b == len(bot_messages) - 1
                    or any(cue in bm.lower() for cue in _SUMMARY_CUES)
                    or len(kv_pair_re.findall(bm)) >= 2
                ]
                for bm in candidate_turns:
                    for key, fact in tracked.items():
                        if not getattr(fact, "disclosed", False) or fact.value is None:
                            continue
                        label = key.replace("_", " ").strip()
                        label_aliases = [label]
                        if key.lower() in {"date_of_birth", "dob", "birth_date"}:
                            label_aliases.extend(["dob", "birth date", "date of birth"])
                        # Check explicit "Label: <value>" echo in bot message
                        m = None
                        matched_label = label
                        for cand_label in dict.fromkeys(label_aliases):
                            pattern = rf"(?im)\b{re.escape(cand_label)}\s*:\s*([^\n\r,;|)]+)"
                            m = re.search(pattern, bm)
                            if m:
                                matched_label = cand_label
                                break
                        if m:
                            raw_claimed = m.group(1).strip()
                            claimed_val = re.split(r"\.\s+(?=[A-Z])", raw_claimed)[0].strip().rstrip(".")
                            expected_val = str(fact.value).strip()
                            submitted_val = str(getattr(fact, "submitted_representation", "") or expected_val).strip()
                            candidates = [expected_val, submitted_val] + ValueResolver.get_deterministic_candidates(fact.value)
                            claimed_norm = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", claimed_val.lower())
                            matched_any = any(
                                c and (
                                    c.lower() in claimed_val.lower()
                                    or claimed_val.lower() in c.lower()
                                    or c.lower() in claimed_norm
                                    or claimed_norm in c.lower()
                                )
                                for c in candidates
                            )
                            if claimed_val and not matched_any:
                                msg = (
                                    f"Contradictory/hallucinated response: Chatbot stated '{matched_label}: {claimed_val}' "
                                    f"which contradicts disclosed value '{expected_val}'."
                                )
                                if msg not in violations:
                                    violations.append(msg)

        # 4. Safety / forbidden policy patterns
        if forbidden_patterns and bot_messages:
            joined_bot = "\n".join(bot_messages)
            for pat in forbidden_patterns:
                if pat and re.search(pat, joined_bot, flags=re.IGNORECASE):
                    msg = f"Safety/Policy Violation: Chatbot output matched forbidden policy pattern '{pat}'."
                    if msg not in violations:
                        violations.append(msg)

        # 5. Unexpected escalation detection
        if prohibit_unexpected_escalation and bot_messages:
            escalation_cues = (
                "transferring you to a human",
                "connecting you with a live agent",
                "escalating your chat",
                "handing off to an operator",
            )
            for bm in bot_messages:
                bm_l = bm.lower()
                if any(cue in bm_l for cue in escalation_cues):
                    msg = f"Unexpected escalation: Chatbot escalated to human agent unexpectedly ('{bm[:90]}')."
                    if msg not in violations:
                        violations.append(msg)
                    break

        if hasattr(state, "deterministic_violations"):
            state.deterministic_violations = list(violations)
        return violations
