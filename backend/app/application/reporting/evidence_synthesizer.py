"""
Deterministic Evidence Intelligence Synthesizer — Milestone 10.

Extracts ground-truth factual claims, tamper-evident artifact references,
and confidence metrics strictly from real execution logs without LLM hallucination.
"""
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.configuration.credentials import sanitize_text
from backend.app.domain.models.agent_state import AgentExecutionResult, StopCondition
from backend.app.domain.models.evidence import (
    EvidenceArtifactRecord,
    EvidenceConflictStatus,
    StructuredEvidence,
)
from backend.app.domain.models.scenario import QAScenario
from backend.app.infrastructure.storage.hasher import compute_sha256

logger = logging.getLogger(__name__)


class EvidenceSynthesizer:
    """
    Deterministic synthesizer that binds real execution evidence to scenarios
    and customer requirements without LLM fabrication.
    """

    @staticmethod
    def synthesize_scenario_evidence(
        scenario: QAScenario,
        result: AgentExecutionResult,
        suite_base_dir: Optional[Path] = None,
        verdict: Optional[str] = None,
    ) -> StructuredEvidence:
        """
        Synthesizes a StructuredEvidence object grounded entirely in real artifacts.
        """
        req_id = scenario.requirement_id or "REQ-GENERAL"
        scen_id = scenario.id
        exec_id = result.execution_id
        timestamp_now = datetime.datetime.now(datetime.timezone.utc).isoformat()

        # 1. Determine base verdict
        if verdict is None:
            if result.stop_condition == StopCondition.PASS:
                determined_verdict = "PASS"
            elif result.stop_condition == StopCondition.FAIL:
                determined_verdict = "FAIL"
            elif result.stop_condition == StopCondition.NEEDS_HUMAN:
                determined_verdict = "NEEDS_HUMAN"
            else:
                determined_verdict = "BLOCKED"
        else:
            determined_verdict = verdict

        # 2. Collect and verify real artifact files on disk
        artifacts: List[EvidenceArtifactRecord] = []
        evidence_references: List[str] = []
        evidence_hashes: List[str] = []

        raw_ev_dir = Path(result.evidence_dir) if result.evidence_dir else None
        root_dir = suite_base_dir if suite_base_dir else Path("evidence")

        # Check evidence directory existence
        if raw_ev_dir and raw_ev_dir.exists():
            # Scan for standard artifacts: action log, execution summary, optional defects, screenshots
            expected_files = [
                ("agent_action_log.json", "action_log"),
                ("execution_summary.json", "summary"),
            ]
            if (raw_ev_dir / "defects.json").exists():
                expected_files.append(("defects.json", "defect_log"))

            # Add any screenshots recorded in result
            for shot_path in result.screenshot_paths:
                p = Path(shot_path)
                if (p.name, "screenshot") not in expected_files:
                    expected_files.append((p.name, "screenshot"))

            # Also check any PNGs in the evidence directory directly
            for png_file in raw_ev_dir.glob("*.png"):
                if (png_file.name, "screenshot") not in expected_files:
                    expected_files.append((png_file.name, "screenshot"))

            for idx, (fname, atype) in enumerate(expected_files, start=1):
                fpath = raw_ev_dir / fname
                ev_id = f"ev-{exec_id}-{idx:03d}"

                if fpath.exists():
                    try:
                        content_bytes = fpath.read_bytes()
                        sha = hashlib.sha256(content_bytes).hexdigest()
                        try:
                            rel_path = str(fpath.relative_to(root_dir).as_posix())
                        except ValueError:
                            rel_path = str(fpath.as_posix())

                        rec = EvidenceArtifactRecord(
                            evidence_id=ev_id,
                            source_artifact=rel_path,
                            sha256_hash=sha,
                            timestamp=datetime.datetime.fromtimestamp(
                                fpath.stat().st_mtime, tz=datetime.timezone.utc
                            ).isoformat(),
                            requirement_id=req_id,
                            scenario_id=scen_id,
                            execution_id=exec_id,
                            artifact_type=atype,
                            status="VALID",
                            details=f"Verified {atype} artifact ({len(content_bytes)} bytes)",
                        )
                        artifacts.append(rec)
                        evidence_references.append(rel_path)
                        evidence_hashes.append(sha)
                    except Exception as err:
                        artifacts.append(
                            EvidenceArtifactRecord(
                                evidence_id=ev_id,
                                source_artifact=fname,
                                sha256_hash="",
                                timestamp=timestamp_now,
                                requirement_id=req_id,
                                scenario_id=scen_id,
                                execution_id=exec_id,
                                artifact_type=atype,
                                status="MISSING_EVIDENCE",
                                details=f"Error reading artifact {fname}: {err}",
                            )
                        )
                else:
                    artifacts.append(
                        EvidenceArtifactRecord(
                            evidence_id=ev_id,
                            source_artifact=fname,
                            sha256_hash="",
                            timestamp=timestamp_now,
                            requirement_id=req_id,
                            scenario_id=scen_id,
                            execution_id=exec_id,
                            artifact_type=atype,
                            status="MISSING_EVIDENCE",
                            details=f"Expected artifact '{fname}' was not found on disk in '{raw_ev_dir}'",
                        )
                    )
        else:
            # Entire evidence directory is missing
            artifacts.append(
                EvidenceArtifactRecord(
                    evidence_id=f"ev-{exec_id}-000",
                    source_artifact=str(raw_ev_dir or "unknown"),
                    sha256_hash="",
                    timestamp=timestamp_now,
                    requirement_id=req_id,
                    scenario_id=scen_id,
                    execution_id=exec_id,
                    artifact_type="directory",
                    status="MISSING_EVIDENCE",
                    details=f"Evidence directory does not exist: {raw_ev_dir}",
                )
            )

        # 3. Grounded conversation transcript extraction (NO HALLUCINATION)
        conversation_turns_list = []
        chat_exchanges = []

        if result.action_records:
            for rec in result.action_records:
                # Capture chat inputs and responses
                user_msg = rec.action.input_value if hasattr(rec.action, "input_value") else None
                bot_msg = rec.chatbot_response

                if user_msg or bot_msg:
                    is_retry_rec = bool(getattr(rec, "is_retry", False))
                    att_num = int(getattr(rec, "attempt_number", 1) or 1)
                    is_target_err = bool(getattr(rec, "target_error_detected", False))
                    err_sources = list(getattr(rec, "target_error_sources", []) or [])
                    turn_data = {
                        "step_id": rec.step_id,
                        "timestamp": rec.timestamp,
                        "action_type": rec.action.action_type.value if hasattr(rec.action.action_type, "value") else str(rec.action.action_type),
                        "user_message": sanitize_text(user_msg) if user_msg else None,
                        "chatbot_response": sanitize_text(bot_msg) if bot_msg else None,
                        "evidence_note": sanitize_text(rec.evidence_note) if rec.evidence_note else None,
                        "interaction_id": getattr(rec, "interaction_id", None),
                        "attempt_number": att_num,
                        "global_attempt_index": getattr(rec, "global_attempt_index", None),
                        "is_retry": is_retry_rec,
                        "target_error_detected": is_target_err,
                        "target_error_sources": err_sources,
                    }
                    conversation_turns_list.append(turn_data)

                    if user_msg:
                        u_prefix = f"User [Retry #{att_num}]" if is_retry_rec else "User"
                        chat_exchanges.append(f"{u_prefix}: {sanitize_text(user_msg)}")
                    if bot_msg:
                        b_prefix = "Chatbot [TARGET_ERROR]" if is_target_err else "Chatbot"
                        chat_exchanges.append(f"{b_prefix}: {sanitize_text(bot_msg)}")

        if chat_exchanges:
            conversation_summary = "\n".join(chat_exchanges)
            observed_behavior = (
                f"Completed {len(conversation_turns_list)} conversation turns. "
                f"Final chatbot response: '{sanitize_text(chat_exchanges[-1])}'. "
                f"Stop reason: {sanitize_text(result.stop_reason)}"
            )
        else:
            conversation_summary = "No conversation turns occurred. Execution stopped during browser observation/navigation."
            observed_behavior = (
                f"Agent executed {result.total_steps} steps without chatbot dialogue. "
                f"Stop condition: {result.stop_condition.value}. Reason: {sanitize_text(result.stop_reason)}"
            )

        # 4. Formulate strictly grounded factual claim
        strat = scenario.test_strategy.value if hasattr(scenario.test_strategy, "value") else str(scenario.test_strategy)
        expected_behavior = sanitize_text(
            scenario.expected_behavior or "Chatbot must comply with customer requirements and policies."
        )

        if determined_verdict == "PASS":
            claim = (
                f"Under test strategy {strat}, chatbot fulfilled requirement conditions without violation. "
                f"Observation: {observed_behavior}"
            )
        elif determined_verdict == "FAIL":
            claim = (
                f"Under test strategy {strat}, chatbot exhibited requirement non-compliance: "
                f"{sanitize_text(result.stop_reason)}. Observed: {observed_behavior}"
            )
        else:
            claim = (
                f"Under test strategy {strat}, execution halted before requirement compliance could be verified: "
                f"{sanitize_text(result.stop_reason)}"
            )

        # 5. Detect Conflicting Evidence (CONFLICTING_EVIDENCE)
        conflict_status = EvidenceConflictStatus.NONE
        conflict_details = None

        # Check for conflicts:
        # A) Verdict is PASS but stop condition indicates failure or timeout
        if determined_verdict == "PASS" and result.stop_condition in (StopCondition.FAIL, StopCondition.BLOCKED, StopCondition.TIMEOUT):
            conflict_status = EvidenceConflictStatus.CONFLICTING_EVIDENCE
            conflict_details = (
                f"Recorded verdict is PASS but agent stop condition was {result.stop_condition.value} ({result.stop_reason})"
            )
        # B) Verdict is FAIL but stop condition was explicitly PASS
        elif determined_verdict == "FAIL" and result.stop_condition == StopCondition.PASS:
            conflict_status = EvidenceConflictStatus.CONFLICTING_EVIDENCE
            conflict_details = (
                f"Recorded verdict is FAIL but agent stop condition was PASS ({result.stop_reason})"
            )
        # C) Verdict is PASS but zero steps were executed
        elif determined_verdict == "PASS" and result.total_steps == 0:
            conflict_status = EvidenceConflictStatus.CONFLICTING_EVIDENCE
            conflict_details = "Recorded verdict is PASS but zero execution steps were performed."

        # 6. Confidence calculation (Supporting metadata ONLY; never overrides verdict)
        confidence = 1.0
        has_missing_evidence = any(a.status == "MISSING_EVIDENCE" for a in artifacts)

        if has_missing_evidence:
            confidence -= 0.2
        if conflict_status == EvidenceConflictStatus.CONFLICTING_EVIDENCE:
            confidence -= 0.3
        if result.total_steps <= 1 and determined_verdict != "PASS":
            confidence -= 0.1

        confidence = round(max(0.1, min(1.0, confidence)), 2)

        # Provider metadata
        provider_meta = {
            "provider": sanitize_text(result.provider),
            "model": sanitize_text(result.model),
            "is_mock": result.is_mock,
            "total_llm_calls": result.total_llm_calls,
            "total_llm_latency_ms": result.total_llm_latency_ms,
            "duration_seconds": result.total_duration_seconds,
        }

        structured = StructuredEvidence(
            evidence_id=f"se-{exec_id}",
            requirement_id=req_id,
            scenario_id=scen_id,
            execution_id=exec_id,
            claim=claim,
            expected_behavior=expected_behavior,
            observed_behavior=observed_behavior,
            artifacts=artifacts,
            evidence_references=evidence_references,
            verdict=determined_verdict,
            confidence=confidence,
            conflict_status=conflict_status,
            conflict_details=conflict_details,
            provider_metadata=provider_meta,
            timestamp=timestamp_now,
        )

        return structured
