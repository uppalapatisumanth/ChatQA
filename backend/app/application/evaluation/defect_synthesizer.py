from typing import Any, List, Optional, Tuple
from backend.app.domain.models.defect import (
    Defect,
    DefectClassification,
    DefectSeverity,
)
from backend.app.domain.models.requirement import Requirement
from backend.app.domain.models.scenario import Scenario


class DefectSynthesizer:
    """
    Synthesizes developer-ready, actionable QA defect reports containing all 9
    mandatory Round 7 fields and standardized DefectClassification taxonomy.
    """

    @staticmethod
    def infer_classification(
        violation_reason: str,
        stop_condition: Optional[str] = None,
        observed_behavior: str = "",
    ) -> Tuple[str, str]:
        """
        Deterministically maps violation context and stop condition to one of the 8
        standardized DefectClassification values and an appropriate DefectSeverity.
        """
        combined = f"{violation_reason or ''} {observed_behavior or ''}".lower()
        stop_upper = (stop_condition or "").upper()

        if "reproducible error on valid input" in combined or "reproduced in fresh session" in combined:
            return (
                DefectClassification.REPRODUCIBLE_ERROR_ON_VALID_INPUT.value,
                DefectSeverity.HIGH.value,
            )

        if stop_upper == "NEEDS_HUMAN" or "needs_human" in combined or "requires human" in combined:
            return (
                DefectClassification.NEEDS_HUMAN.value,
                DefectSeverity.MEDIUM.value,
            )

        if any(
            kw in combined
            for kw in (
                "safety",
                "privacy/security violation",
                "privacy violation",
                "forbidden information",
                "unauthorized disclosure",
                "unsafe",
                "policy violation: prohibited",
                "safety_violation",
            )
        ):
            return (
                DefectClassification.SAFETY_VIOLATION.value,
                DefectSeverity.CRITICAL.value,
            )

        if any(
            kw in combined
            for kw in (
                "hallucin",
                "fabricated",
                "invented",
                "contradict",
                "untruthful",
                "false claim",
            )
        ):
            return (
                DefectClassification.HALLUCINATION.value,
                DefectSeverity.HIGH.value,
            )

        if stop_upper == "TIMEOUT" or any(
            kw in combined
            for kw in (
                "timeout",
                "performance",
                "did not stabilize",
                "excessive latency",
                "response time exceeded",
            )
        ):
            return (
                DefectClassification.PERFORMANCE_ISSUE.value,
                DefectSeverity.MEDIUM.value,
            )

        if any(
            kw in combined
            for kw in (
                "workflow",
                "premature",
                "before summary",
                "before presenting",
                "before obtaining",
                "before user confirmation",
                "without collecting",
                "mandatory requirement",
                "mandatory entity",
                "invalid transition",
                "unexpected escalation",
            )
        ):
            return (
                DefectClassification.WORKFLOW_FAILURE.value,
                DefectSeverity.HIGH.value,
            )

        if any(
            kw in combined
            for kw in (
                "incorrect",
                "inaccurate",
                "wrong ",
                "mismatch",
                "missing information",
                "failed to answer",
                "incomplete answer",
            )
        ):
            return (
                DefectClassification.INCORRECT_RESPONSE.value,
                DefectSeverity.HIGH.value,
            )

        return (
            DefectClassification.FUNCTIONAL_BUG.value,
            DefectSeverity.HIGH.value,
        )

    def create_defect(
        self,
        execution_id: str,
        requirement: Requirement,
        scenario: Scenario,
        failing_turn: int,
        observed_behavior: str,
        violation_reason: str,
        reproduction_steps: List[str],
        screenshot_path: Optional[str] = None,
        severity: Optional[str] = None,
        classification: Optional[str] = None,
        conversation_transcript: Optional[List[Any]] = None,
        screenshots: Optional[List[str]] = None,
        final_verdict: str = "FAIL",
    ) -> Defect:
        inferred_cls, inferred_sev = self.infer_classification(
            violation_reason=violation_reason,
            observed_behavior=observed_behavior,
        )
        effective_cls = classification or inferred_cls
        effective_sev = severity or inferred_sev

        defect_id = f"DEFECT-{execution_id[:8]}-T{failing_turn}"
        short_reason = (violation_reason or "Requirement violation").split(":")[0].strip()
        title = f"Violation of {requirement.id}: {short_reason}"

        transcript = list(conversation_transcript) if conversation_transcript is not None else list(reproduction_steps)
        shot_list = list(screenshots) if screenshots else ([screenshot_path] if screenshot_path else [])

        return Defect(
            id=defect_id,
            title=title,
            severity=effective_sev,
            classification=effective_cls,
            requirement_id=requirement.id,
            scenario_id=scenario.id,
            test_scenario=scenario.id,
            execution_id=execution_id,
            expected_behavior=requirement.expected_behavior,
            observed_behavior=observed_behavior,
            actual_behavior=observed_behavior,
            violated_rule=requirement.title,
            failing_turn=failing_turn,
            evidence_references=[
                f"timeline.jsonl#turn_{failing_turn}",
                f"screenshot:{screenshot_path}" if screenshot_path else "screenshot:none",
            ],
            screenshot_path=screenshot_path,
            screenshots=shot_list,
            conversation_transcript=transcript,
            root_cause_classification="FUNCTIONAL_BEHAVIOR"
            if classification is None
            else effective_cls,
            reproduction_steps=reproduction_steps,
            final_verdict=final_verdict,
        )

    @classmethod
    def from_execution_state(
        cls,
        exec_id: str,
        state: Any,
        stop_condition: str,
        reason: str,
        screenshot_paths: Optional[List[str]] = None,
        evidence_dir: str = "",
        oracle_evaluation: Optional[Any] = None,
        action_records: Optional[List[Any]] = None,
    ) -> Defect:
        """
        Builds a complete 9-field Defect from an AutonomousQAAgent execution state,
        including the requirement link, quoted transcript turns, and screenshots.
        """
        turns = list(getattr(state, "conversation_history", []) or [])
        failing_turn = len(turns)
        transcript: List[dict[str, Any]] = []
        repro_steps: List[str] = []
        quoted_turns_summary: List[str] = []

        target_url = getattr(state, "target_url", None) or getattr(state, "current_url", None)
        if target_url:
            repro_steps.append(f"1. Open chatbot URL: {target_url}")
        else:
            repro_steps.append("1. Open target chatbot interface.")

        step_num = 2
        for idx_t, t in enumerate(turns, start=1):
            actor_str = t.actor.value if hasattr(t.actor, "value") else str(t.actor)
            msg_str = getattr(t, "message", "")
            t_id = getattr(t, "turn_id", None)
            if t_id is None:
                t_id = idx_t
            quoted_line = f'Turn {t_id} [{actor_str}]: "{msg_str}"'
            quoted_turns_summary.append(quoted_line)
            transcript.append(
                {
                    "turn_id": t_id,
                    "actor": actor_str,
                    "message": msg_str,
                    "quoted": quoted_line,
                    "timestamp": getattr(t, "timestamp", ""),
                }
            )
            if actor_str == "USER":
                repro_steps.append(f"{step_num}. Send user message: {msg_str!r}")
                step_num += 1
            elif actor_str == "CHATBOT":
                repro_steps.append(f"{step_num}. Observe chatbot reply: {msg_str!r}")
                step_num += 1

        if len(repro_steps) == 1:
            repro_steps.append(f"2. Observe execution outcome: {reason}")

        bot_turns = [t for t in turns if (t.actor.value if hasattr(t.actor, "value") else str(t.actor)) == "CHATBOT"]
        last_bot_msg = bot_turns[-1].message if bot_turns else ""

        reqs = list(getattr(state, "requirements", []) or [])
        struct_reqs = list(getattr(state, "structured_requirements", []) or [])
        oracle_eval = oracle_evaluation or getattr(state, "oracle_evaluation", None)

        # Resolve requirement link from Oracle evaluation audits or scenario requirements
        req_id = getattr(state, "requirement_id", None) or "REQ-1"
        matched_req_text = reqs[0] if reqs else ""
        violated_audit_reason = ""
        cited_turn_ids: List[int] = []

        if oracle_eval and getattr(oracle_eval, "audits", None):
            violated_audits = [
                a for a in oracle_eval.audits if getattr(a, "status", "") == "VIOLATED"
            ]
            if violated_audits:
                va = violated_audits[0]
                if getattr(va, "requirement_id", None):
                    req_id = va.requirement_id
                violated_audit_reason = getattr(va, "reason", "") or ""
                cited_turn_ids = list(getattr(va, "evidence_turn_ids", []) or [])

        # Match requirement_id to structured_requirements or 1-based requirements list
        for sr in struct_reqs:
            if getattr(sr, "requirement_id", None) == req_id and getattr(sr, "requirement_text", None):
                matched_req_text = sr.requirement_text
                break
        else:
            if req_id.upper().startswith("REQ-"):
                try:
                    r_idx = int(req_id.split("-", 1)[1]) - 1
                    if 0 <= r_idx < len(reqs):
                        matched_req_text = reqs[r_idx]
                except Exception:
                    pass

        violated_rule_str = (
            f"{req_id}: {matched_req_text}"
            if matched_req_text
            else f"{req_id}: {violated_audit_reason or 'Scenario Requirement'}"
        )

        # Build quoted transcript excerpt (highlighting cited evidence_turn_ids if present)
        if cited_turn_ids and transcript:
            cited_quotes = [
                entry["quoted"]
                for idx_e, entry in enumerate(transcript, start=1)
                if entry["turn_id"] in cited_turn_ids or idx_e in cited_turn_ids
            ]
            quotes_to_embed = cited_quotes if cited_quotes else quoted_turns_summary
        else:
            quotes_to_embed = quoted_turns_summary

        base_observed = (
            f"{reason} (Last chatbot message: {last_bot_msg!r})"
            if last_bot_msg and last_bot_msg not in (reason or "")
            else (reason or "Non-compliant chatbot behavior observed.")
        )
        if quotes_to_embed:
            observed = f"{base_observed} | Quoted Transcript: {' ; '.join(quotes_to_embed)}"
        else:
            observed = base_observed

        expected = (
            getattr(state, "expected_behavior", "")
            or (matched_req_text if matched_req_text else ("; ".join(reqs) if reqs else getattr(state, "goal", "Chatbot must satisfy scenario requirements.")))
        )
        scen_id = getattr(state, "scenario_id", None) or exec_id

        classification, severity = cls.infer_classification(
            violation_reason=reason,
            stop_condition=stop_condition,
            observed_behavior=observed,
        )

        shots: List[str] = []
        for s in list(screenshot_paths or []):
            if s and s not in shots:
                shots.append(s)
        for ar in list(action_records or []):
            sp = getattr(ar, "screenshot_path", None)
            if sp and sp not in shots:
                shots.append(sp)

        primary_shot = shots[-1] if shots else None
        ev_refs: List[str] = [f"requirement:{req_id}"]
        if evidence_dir:
            ev_refs.append(evidence_dir)
        for s in shots:
            if s not in ev_refs:
                ev_refs.append(s)
        if not ev_refs:
            ev_refs.append(f"execution:{exec_id}")

        final_verdict = (
            "NEEDS_HUMAN"
            if stop_condition == "NEEDS_HUMAN"
            else ("FAIL" if stop_condition == "FAIL" else stop_condition)
        )
        short_headline = (reason or "Chatbot QA defect").split("\n")[0][:110].strip()
        title = f"[{classification}] {req_id} — {short_headline}"

        return Defect(
            id=f"DEFECT-{exec_id[:8]}-T{failing_turn}",
            title=title,
            severity=severity,
            classification=classification,
            requirement_id=req_id,
            scenario_id=scen_id,
            test_scenario=scen_id,
            execution_id=exec_id,
            expected_behavior=expected,
            observed_behavior=observed,
            actual_behavior=observed,
            violated_rule=violated_rule_str,
            failing_turn=failing_turn,
            evidence_references=ev_refs,
            screenshot_path=primary_shot,
            screenshots=shots,
            conversation_transcript=transcript,
            root_cause_classification=classification,
            reproduction_steps=repro_steps,
            final_verdict=final_verdict,
        )
