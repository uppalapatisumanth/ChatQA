"""
Unified QA Report Generator — Milestone 10 & Round 7 (Dual Format: JSON + Markdown).

Generates machine-readable JSON and human-readable Markdown reports from the
same underlying ScenarioSuiteResult model with full traceability:
Requirement -> Scenario -> Execution -> Evidence -> Defect -> Verdict.
"""
import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from backend.app.domain.models.defect import Defect
from backend.app.domain.models.scenario import (
    ScenarioSuiteResult,
)

logger = logging.getLogger(__name__)


class QAReportGenerator:
    """
    Generates cohesive, dual-format QA audit reports (JSON and Markdown)
    strictly from a single ScenarioSuiteResult data model.
    """

    REPORT_SCHEMA_VERSION = "1.0"

    @classmethod
    def _aggregate_defects_and_distributions(
        cls, suite_result: ScenarioSuiteResult
    ) -> Tuple[List[Defect], Dict[str, int], Dict[str, int], int]:
        all_defects: List[Defect] = list(suite_result.defects or [])
        seen_ids = {d.id for d in all_defects}
        for sc in suite_result.scenario_executions:
            for d in sc.defects or []:
                if d.id not in seen_ids:
                    all_defects.append(d)
                    seen_ids.add(d.id)

        cls_summary: Dict[str, int] = dict(suite_result.defect_classification_summary or {})
        sev_dist: Dict[str, int] = dict(suite_result.severity_distribution or {})

        if not cls_summary and all_defects:
            for d in all_defects:
                c_key = d.classification or d.root_cause_classification or "FUNCTIONAL_BUG"
                cls_summary[c_key] = cls_summary.get(c_key, 0) + 1

        if not sev_dist and all_defects:
            for d in all_defects:
                s_key = d.severity or "HIGH"
                sev_dist[s_key] = sev_dist.get(s_key, 0) + 1

        needs_human_count = suite_result.needs_human_scenarios or sum(
            1
            for sc in suite_result.scenario_executions
            if sc.verdict == "NEEDS_HUMAN" or sc.stop_condition == "NEEDS_HUMAN"
        )
        return all_defects, cls_summary, sev_dist, needs_human_count

    @classmethod
    def generate_json_report(cls, suite_result: ScenarioSuiteResult) -> str:
        """
        Serializes the complete ScenarioSuiteResult model into formatted,
        schema-validated JSON with execution summary, defect classification breakdown,
        severity distribution, screenshots, transcripts, duration, and reproduction steps.
        """
        all_defects, cls_summary, sev_dist, needs_human_count = (
            cls._aggregate_defects_and_distributions(suite_result)
        )

        suite_dict = suite_result.model_dump()
        suite_dict["report_schema_version"] = cls.REPORT_SCHEMA_VERSION
        if not suite_dict.get("created_at"):
            suite_dict["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

        suite_dict["needs_human_scenarios"] = needs_human_count
        suite_dict["defects"] = [d.model_dump() for d in all_defects]
        suite_dict["defect_classification_summary"] = cls_summary
        suite_dict["severity_distribution"] = sev_dist
        suite_dict["execution_summary"] = {
            "suite_id": suite_result.suite_id,
            "policy": suite_result.policy,
            "total_scenarios": suite_result.total_scenarios,
            "passed_scenarios": suite_result.passed_scenarios,
            "failed_scenarios": suite_result.failed_scenarios,
            "blocked_scenarios": suite_result.blocked_scenarios,
            "needs_human_scenarios": needs_human_count,
            "total_defects": len(all_defects),
            "execution_duration_seconds": suite_result.total_duration_seconds,
            "defect_classification_summary": cls_summary,
            "severity_distribution": sev_dist,
            "reliability_telemetry": dict(getattr(suite_result, "reliability_telemetry", None) or {}),
        }

        return json.dumps(suite_dict, indent=2, default=str)

    @classmethod
    def generate_markdown_report(cls, suite_result: ScenarioSuiteResult) -> str:
        """
        Generates a human-readable Markdown QA audit report following Goals 6 & 7
        and Round 7 Workstream E actionable reporting standards.
        """
        created_at = suite_result.created_at or datetime.datetime.now(datetime.timezone.utc).isoformat()
        all_defects, cls_summary, sev_dist, needs_human_count = (
            cls._aggregate_defects_and_distributions(suite_result)
        )

        lines = [
            "# ChatQA Pro — Autonomous QA Execution Report",
            "",
            f"**Report Schema Version**: `{cls.REPORT_SCHEMA_VERSION}`  ",
            f"**Suite ID**: `{suite_result.suite_id}`  ",
            f"**Generated At**: `{created_at}`  ",
            f"**Execution Policy**: `{suite_result.policy}`  ",
            f"**Total Duration**: `{suite_result.total_duration_seconds:.2f}s`  ",
            f"**Coverage Score**: `{suite_result.coverage_score:.2f}`  ",
            "",
            "---",
            "",
            "## Executive Summary",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| **Total Scenarios** | {suite_result.total_scenarios} |",
            f"| **Candidate Scenarios** | {suite_result.candidate_scenarios_count} |",
            f"| **Executed Scenarios** | {suite_result.executed_scenarios_count} |",
            f"| **Skipped Scenarios** | {suite_result.skipped_scenarios_count} |",
            f"| **Scenarios Passed** | {suite_result.passed_scenarios} |",
            f"| **Scenarios Failed** | {suite_result.failed_scenarios} |",
            f"| **Scenarios Needs Human** | {needs_human_count} |",
            f"| **Scenarios Blocked** | {suite_result.blocked_scenarios} |",
            f"| **Total Defects Recorded** | {len(all_defects)} |",
            f"| **Execution Duration** | {suite_result.total_duration_seconds:.2f}s |",
            f"| **Early Termination Triggered** | {'YES' if suite_result.early_termination_triggered else 'NO'} |",
        ]

        suite_rel = getattr(suite_result, "reliability_telemetry", None) or {}
        if suite_rel:
            lines.extend([
                f"| **Target Interaction Attempts** | {suite_rel.get('total_target_attempts', 0)} |",
                f"| **Unique Target Errors (deduped 1/attempt)** | {suite_rel.get('unique_target_errors', 0)} |",
                f"| **Target Retries Executed** | {suite_rel.get('retries_executed', 0)} |",
                f"| **Target Error Rate** | `{suite_rel.get('formatted_error_rate', '0 / 0 = 0.0% (n=0)')}` |",
            ])

        if suite_result.early_termination_triggered:
            lines.extend([
                f"| **Early Termination Reason** | {suite_result.early_termination_reason or 'N/A'} |",
                f"| **Estimated Time Saved** | ~{suite_result.estimated_time_saved_seconds:.1f}s |",
            ])

        # Defect Classification Summary & Severity Distribution
        lines.extend([
            "",
            "### Defect Classification Summary",
            "",
        ])
        if cls_summary:
            lines.extend([
                "| Classification | Count |",
                "| :--- | :--- |",
            ])
            for c_name, c_cnt in sorted(cls_summary.items()):
                lines.append(f"| `{c_name}` | {c_cnt} |")
        else:
            lines.append("*(No defects recorded)*")

        lines.extend([
            "",
            "### Severity Distribution",
            "",
        ])
        if sev_dist:
            lines.extend([
                "| Severity | Count |",
                "| :--- | :--- |",
            ])
            for s_name, s_cnt in sorted(sev_dist.items()):
                lines.append(f"| `{s_name}` | {s_cnt} |")
        else:
            lines.append("*(No defects recorded)*")

        lines.extend([
            "",
            "---",
            "",
            "## 1. Requirement Reports",
            "",
        ])

        for req_id, rv in suite_result.requirement_rollups.items():
            lines.append(f"### Requirement: `{req_id}`")
            lines.append("")
            lines.append(f"- **Verdict**: **`{rv.verdict}`**")
            lines.append(
                f"- **Reason**: {rv.reason or ('Requirement verified compliant across all executed scenarios.' if rv.verdict == 'PASS' else 'Requirement violation detected.')}"
            )

            exec_scen_str = (
                ", ".join(f"`{s}`" for s in rv.scenarios_executed)
                if rv.scenarios_executed
                else ", ".join(f"`{s.scenario_id}`" for s in rv.scenarios)
            )
            lines.append(
                f"- **Scenarios Executed**: {exec_scen_str or '(none)'} "
                f"({len(rv.scenarios)} total: {rv.passed_scenarios} passed, {rv.failed_scenarios} failed, "
                f"{rv.needs_human_scenarios} needs-human, {rv.blocked_scenarios} blocked)"
            )

            skip_scen_str = (
                ", ".join(f"`{s}`" for s in rv.scenarios_skipped)
                if rv.scenarios_skipped
                else ", ".join(f"`{s.scenario_id}`" for s in suite_result.skipped_scenarios if s.requirement_id == req_id)
            )
            lines.append(f"- **Scenarios Skipped**: {skip_scen_str or '(none)'}")

            ev_refs = list(rv.evidence_references)
            if not ev_refs:
                for sc in rv.scenarios:
                    ev_refs.extend(sc.evidence_references)
            ev_refs = list(dict.fromkeys(ev_refs))
            lines.append("- **Evidence References**:")
            if ev_refs:
                for ref in ev_refs:
                    lines.append(f"  - `{ref}`")
            else:
                lines.append("  - *(No external evidence files captured)*")

            prov_info = rv.provider_telemetry or suite_result.generation_telemetry
            prov_name = prov_info.get("final_provider") or prov_info.get("provider", "unknown")
            model_name = prov_info.get("final_model") or prov_info.get("model", "unknown")
            fb_prov = prov_info.get("fallback_provider")
            fb_str = (
                f" (Fallback occurred from {prov_info.get('preferred_provider')} to {fb_prov})"
                if fb_prov
                else " (No fallback)"
            )
            lines.append(f"- **Provider / Fallback Info**: `{prov_name}` / `{model_name}`{fb_str}")

            total_req_duration = rv.total_duration_seconds or sum(s.duration_seconds for s in rv.scenarios)
            total_req_llm = rv.total_llm_calls or sum(getattr(s, "total_steps", 0) for s in rv.scenarios)
            lines.append(f"- **Total Duration**: `{total_req_duration:.2f}s`")
            lines.append(f"- **LLM Call Count**: `{total_req_llm}`")
            lines.append("")

        lines.extend([
            "---",
            "",
            "## 2. Scenario Reports",
            "",
        ])

        for idx, sc in enumerate(suite_result.scenario_executions, start=1):
            lines.append(f"### Scenario {idx:02d}: `{sc.scenario_id}`")
            lines.append("")
            lines.append(f"- **Scenario**: `{sc.scenario_id}` (Requirement: `{sc.requirement_id}`)")
            lines.append(f"- **Objective**: {sc.objective}")
            lines.append(f"- **Strategy**: `{sc.test_strategy}`")
            lines.append(f"- **Expected Behavior**: {sc.expected_behavior or 'Chatbot complies with customer specification.'}")
            lines.append(f"- **Observed Behavior**: {sc.observed_behavior or sc.stop_reason}")

            lines.append("- **Conversation Summary**:")
            if sc.conversation_summary and sc.conversation_summary.strip():
                lines.append("```text")
                lines.append(sc.conversation_summary.strip())
                lines.append("```")
            else:
                lines.append("  *(No conversation turns recorded)*")

            lines.append("- **Conversation Transcript**:")
            if sc.conversation_turns:
                lines.append("```text")
                for ct in sc.conversation_turns:
                    att_n = ct.get("attempt_number", 1)
                    retry_lbl = f" [Attempt #{att_n} | RETRY]" if ct.get("is_retry") else (f" [Attempt #{att_n}]" if att_n and att_n > 1 else "")
                    err_lbl = " [TARGET_ERROR]" if ct.get("target_error_detected") else ""
                    if ct.get("user_message"):
                        lines.append(f"[Step {ct.get('step_id', '?')}]{retry_lbl} USER: {ct['user_message']}")
                    if ct.get("chatbot_response"):
                        lines.append(f"[Step {ct.get('step_id', '?')}]{retry_lbl}{err_lbl} CHATBOT: {ct['chatbot_response']}")
                lines.append("```")
            elif sc.conversation_summary and sc.conversation_summary.strip():
                lines.append("  *(See Conversation Summary above)*")
            else:
                lines.append("  *(No dialogue transcript recorded)*")

            # Screenshots
            shot_list = list(sc.screenshots or [])
            if not shot_list:
                shot_list = [r for r in sc.evidence_references if str(r).lower().endswith(".png")]
            lines.append("- **Screenshots**:")
            if shot_list:
                for shot in shot_list:
                    lines.append(f"  - `{shot}`")
            else:
                lines.append("  - *(No screenshots captured)*")

            # Reproduction Instructions
            lines.append("- **Reproduction Instructions**:")
            if sc.reproduction_instructions:
                for step_line in sc.reproduction_instructions:
                    lines.append(f"  - {step_line}")
            elif sc.defects and sc.defects[0].reproduction_steps:
                for step_line in sc.defects[0].reproduction_steps:
                    lines.append(f"  - {step_line}")
            else:
                lines.append(f"  - Re-run scenario `{sc.scenario_id}` against target chatbot and inspect `{sc.evidence_dir or 'evidence'}`.")

            # Evidence references & hashes
            lines.append("- **Evidence References**:")
            if sc.artifacts:
                for art in sc.artifacts:
                    status_flag = f" [{art.status}]" if art.status != "VALID" else ""
                    sha_display = f" (SHA-256: `{art.sha256_hash[:16]}...`)" if art.sha256_hash else ""
                    lines.append(f"  - `{art.source_artifact}`{status_flag}{sha_display}")
            elif sc.evidence_references:
                for ref in sc.evidence_references:
                    lines.append(f"  - `{ref}`")
            else:
                lines.append(f"  - Directory: `{sc.evidence_dir}`")

            lines.append(f"- **Verdict**: **`{sc.verdict}`** (`{sc.stop_condition}`: {sc.stop_reason})")
            conf_str = f"`{sc.confidence:.2f}` (Supporting metadata; does not alter verdict)"
            if sc.structured_evidence and sc.structured_evidence.conflict_status.value != "NONE":
                conf_str += f" — **FLAG**: `{sc.structured_evidence.conflict_status.value}`: {sc.structured_evidence.conflict_details}"
            lines.append(f"- **Confidence**: {conf_str}")

            telemetry = sc.provider_telemetry
            lines.append("- **Execution Telemetry**:")
            lines.append(f"  - Execution ID: `{sc.execution_id}`")
            lines.append(f"  - Steps Executed: `{sc.total_steps}`")
            lines.append(f"  - Duration: `{sc.duration_seconds:.2f}s`")
            if telemetry:
                lines.append(f"  - Provider / Model: `{telemetry.get('provider', 'N/A')}` / `{telemetry.get('model', 'N/A')}`")
                lines.append(f"  - LLM Calls: `{telemetry.get('total_llm_calls', 'N/A')}`")
                lines.append(f"  - LLM Latency: `{telemetry.get('total_llm_latency_ms', 0):.0f}ms`")

            sc_rel = getattr(sc, "reliability_telemetry", None) or {}
            if sc_rel:
                lines.append("- **Target Reliability Telemetry**:")
                lines.append(f"  - Attempts: `{sc_rel.get('total_target_attempts', 0)}`")
                lines.append(f"  - Unique Target Errors (deduped 1/attempt): `{sc_rel.get('unique_target_errors', 0)}`")
                lines.append(f"  - Retries: `{sc_rel.get('retries_executed', 0)}`")
                lines.append(f"  - Target Error Rate: `{sc_rel.get('formatted_error_rate', '0 / 0 = 0.0% (n=0)')}`")
                if sc_rel.get("deduplication_rule"):
                    lines.append(f"  - Deduplication Rule: {sc_rel['deduplication_rule']}")

            lines.append("")

        if suite_result.skipped_scenarios:
            lines.extend([
                "---",
                "",
                "## 3. Skipped Scenarios & Policy Decisions",
                "",
                "| Requirement ID | Scenario ID | Strategy | Priority Score | Reason |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for sk in suite_result.skipped_scenarios:
                lines.append(
                    f"| `{sk.requirement_id}` | `{sk.scenario_id}` | `{sk.test_strategy}` | {sk.priority_score:.2f} | {sk.reason} |"
                )
            lines.append("")

        if all_defects:
            lines.extend([
                "---",
                "",
                "## 4. Actionable Defect Register",
                "",
            ])
            for d_idx, defect in enumerate(all_defects, start=1):
                lines.extend([
                    f"### Defect {d_idx:02d}: `{defect.id}` — {defect.title}",
                    "",
                    f"- **Classification**: `{defect.classification}`",
                    f"- **Severity**: `{defect.severity}`",
                    f"- **Test Scenario**: `{defect.test_scenario}` (Requirement: `{defect.requirement_id}`)",
                    f"- **Final Verdict**: **`{defect.final_verdict}`**",
                    f"- **Expected Behaviour**: {defect.expected_behavior}",
                    f"- **Actual Behaviour**: {defect.actual_behavior}",
                    "- **Reproduction Steps**:",
                ])
                for r_step in defect.reproduction_steps:
                    lines.append(f"  - {r_step}")
                lines.append("- **Screenshots / Evidence**:")
                for ev in (defect.screenshots or defect.evidence_references):
                    lines.append(f"  - `{ev}`")
                if defect.conversation_transcript:
                    lines.append("- **Conversation Transcript**:")
                    lines.append("```json")
                    lines.append(json.dumps(defect.conversation_transcript, indent=2, default=str))
                    lines.append("```")
                lines.append("")

        return "\n".join(lines)

    @classmethod
    def save_reports(
        cls,
        suite_result: ScenarioSuiteResult,
        output_dir: Path,
    ) -> Tuple[Path, Path]:
        """
        Saves both suite_report.json and suite_report.md into output_dir.
        Returns (json_path, markdown_path).
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "suite_report.json"
        md_path = output_dir / "suite_report.md"

        json_content = cls.generate_json_report(suite_result)
        md_content = cls.generate_markdown_report(suite_result)

        with open(json_path, "w", encoding="utf-8") as jf:
            jf.write(json_content)

        with open(md_path, "w", encoding="utf-8") as mf:
            mf.write(md_content)

        logger.info(f"Saved QA reports to {json_path} and {md_path}")
        return json_path, md_path
