"""
Scenario Suite Runner — Milestone 9 (Intelligent Coverage & Execution Optimization).

Executes prioritized QAScenario suites through AutonomousQAAgent with:
  - Coverage-aware candidate selection according to ExecutionPolicy (QUICK, STANDARD, EXHAUSTIVE).
  - Intelligent early termination: confirmed FAIL halts further tests for that requirement in QUICK/STANDARD.
  - Non-masking BLOCKED semantics (BLOCKED never suppresses subsequent tests).
  - Safe parallel execution via isolated Playwright/Agent instances per worker thread.
  - Comprehensive telemetry: candidate count, selected count, skipped count + reasons, coverage score,
    early termination status, and estimated time saved.
  - Requirement-level rollup and full traceability:
      Requirement -> Scenario -> Execution -> Evidence -> Verdict
"""
import concurrent.futures
import datetime
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.scenarios.prioritizer import ScenarioPrioritizer, SelectionResult
from backend.app.domain.models.agent_state import AgentExecutionResult, StopCondition
from backend.app.domain.models.scenario import (
    ExecutionPolicy,
    QAScenario,
    RequirementVerdict,
    ScenarioExecutionRecord,
    ScenarioSuiteResult,
    SkippedScenarioRecord,
)
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.application.reporting.evidence_synthesizer import EvidenceSynthesizer
from backend.app.application.reporting.report_generator import QAReportGenerator

logger = logging.getLogger(__name__)


class ScenarioSuiteRunner:
    """
    Executes suites of QAScenario instances and aggregates results with requirement rollups,
    intelligent early termination, and safe parallel execution.
    """

    def __init__(
        self,
        agent: AutonomousQAAgent,
        suite_id: Optional[str] = None,
        agent_factory: Optional[Callable[[], AutonomousQAAgent]] = None,
    ):
        self.agent = agent
        self.suite_id = suite_id or f"suite-{int(time.time())}"
        self.agent_factory = agent_factory or self._default_agent_factory

    @staticmethod
    def _resolve_evidence_base(agent_obj: Any) -> Path:
        raw_ev = getattr(agent_obj, "evidence_dir", "evidence")
        raw_str = str(raw_ev) if isinstance(raw_ev, (str, Path)) else "evidence"
        env_ev = os.environ.get("CHATQA_EVIDENCE_DIR")
        if env_ev and (raw_str == "evidence" or raw_str.startswith(("evidence/", "evidence\\"))):
            rel_sub = raw_str[len("evidence"):].lstrip("/\\")
            return (Path(env_ev) / rel_sub) if rel_sub else Path(env_ev)
        return Path(raw_str)

    def _default_agent_factory(self) -> AutonomousQAAgent:
        """
        Factory creating an isolated AutonomousQAAgent with a fresh PlaywrightAdapter
        for thread-safe parallel execution.
        """
        worker_playwright = PlaywrightAdapter()
        return AutonomousQAAgent(
            provider=self.agent.provider,
            playwright_adapter=worker_playwright,
            page_observer=PageObserver(),
            readiness_detector=self.agent.readiness_detector,
            overlay_handler=self.agent.overlay_handler,
            router=self.agent.router,
            evidence_dir=str(self.agent.evidence_dir),
            reliability_error_rate_threshold_pct=getattr(self.agent, "reliability_error_rate_threshold_pct", None),
            reliability_min_sample_size=getattr(self.agent, "reliability_min_sample_size", None),
        )

    def run_suite(
        self,
        scenarios: List[QAScenario],
        target_url: str,
        credentials: Optional[Dict[str, str]] = None,
        headless: bool = True,
        generation_telemetry: Optional[Dict[str, Any]] = None,
        policy: Union[ExecutionPolicy, str] = ExecutionPolicy.STANDARD,
        max_workers: int = 1,
    ) -> ScenarioSuiteResult:
        """
        Executes scenarios with prioritization, coverage selection, early termination,
        and optional parallel execution.
        """
        t0 = time.perf_counter()

        # Normalize execution policy
        if isinstance(policy, str):
            policy = ExecutionPolicy(policy.upper())

        # 1. Prioritize and select scenarios based on policy
        prioritizer = ScenarioPrioritizer()
        selection: SelectionResult = prioritizer.select_scenarios(scenarios, policy=policy)
        selected_scenarios = selection.selected_scenarios
        all_skipped: List[SkippedScenarioRecord] = list(selection.skipped_scenarios)

        total_candidates = len(scenarios)
        total_selected = len(selected_scenarios)

        print(f"\n{'='*75}")
        print(f"[SCENARIO SUITE] Starting Suite: {self.suite_id}")
        print(f"[SCENARIO SUITE] Policy:         {policy.value}")
        print(f"[SCENARIO SUITE] Candidates:     {total_candidates}")
        print(f"[SCENARIO SUITE] Selected:       {total_selected}")
        print(f"[SCENARIO SUITE] Policy Skipped: {len(all_skipped)}")
        print(f"[SCENARIO SUITE] Coverage Score: {selection.coverage_score:.2f}")
        print(f"[SCENARIO SUITE] Concurrency:    {max_workers} worker(s)")
        print(f"[SCENARIO SUITE] Target URL:     {target_url}")
        print(f"{'='*75}\n")

        execution_records: List[ScenarioExecutionRecord] = []
        requirement_scenarios: Dict[str, List[ScenarioExecutionRecord]] = {}
        failed_requirements: set[str] = set()

        early_termination_triggered = False
        early_termination_reason: Optional[str] = None

        if max_workers <= 1:
            # ── SEQUENTIAL EXECUTION WITH EARLY TERMINATION ───────────────────
            for idx, scenario in enumerate(selected_scenarios, start=1):
                req_id = scenario.requirement_id or "REQ-GENERAL"
                strat = scenario.test_strategy.value if hasattr(scenario.test_strategy, "value") else str(scenario.test_strategy)

                # Check if requirement already failed and early termination applies
                if req_id in failed_requirements and policy in (ExecutionPolicy.QUICK, ExecutionPolicy.STANDARD):
                    skip_rec = SkippedScenarioRecord(
                        scenario_id=scenario.id,
                        requirement_id=req_id,
                        test_strategy=strat,
                        reason=f"Early termination: requirement {req_id} already confirmed failed",
                        priority_score=0.0,
                    )
                    all_skipped.append(skip_rec)
                    print(f"  [SCENARIO {idx}/{total_selected}] SKIPPED: {scenario.id} (Requirement {req_id} already failed)")
                    continue

                print(f"\n--- [SCENARIO {idx}/{total_selected}] {scenario.id} [{strat}] ---")
                print(f"    Requirement: {req_id}")
                print(f"    Objective:   {scenario.objective or scenario.goal}")

                exec_id = f"{self.suite_id}-{scenario.id}"
                rec = self._execute_single_scenario(
                    agent=self.agent,
                    scenario=scenario,
                    target_url=target_url,
                    credentials=credentials,
                    headless=headless,
                    exec_id=exec_id,
                )

                execution_records.append(rec)
                requirement_scenarios.setdefault(req_id, []).append(rec)
                print(f"--- [SCENARIO {idx}/{total_selected}] VERDICT: {rec.verdict} ({rec.stop_condition}) in {rec.duration_seconds:.1f}s ---\n")

                # Early termination condition
                if rec.verdict == "FAIL" and policy in (ExecutionPolicy.QUICK, ExecutionPolicy.STANDARD):
                    failed_requirements.add(req_id)
                    early_termination_triggered = True
                    early_termination_reason = (
                        f"Early termination under {policy.value}: Defect found in {scenario.id} [{strat}]"
                    )
                    print(f"[EARLY TERMINATION] Halting further scenarios for failed requirement: {req_id}")

                    # Mark remaining unexecuted scenarios in this requirement as skipped
                    for remaining in selected_scenarios[idx:]:
                        rem_req = remaining.requirement_id or "REQ-GENERAL"
                        if rem_req == req_id:
                            rem_strat = remaining.test_strategy.value if hasattr(remaining.test_strategy, "value") else str(remaining.test_strategy)
                            all_skipped.append(
                                SkippedScenarioRecord(
                                    scenario_id=remaining.id,
                                    requirement_id=rem_req,
                                    test_strategy=rem_strat,
                                    reason=f"Early termination triggered by failure in {scenario.id}",
                                    priority_score=0.0,
                                )
                            )
                    break

        else:
            # ── PARALLEL EXECUTION WITH ISOLATED AGENTS ──────────────────────
            print(f"[PARALLEL EXECUTION] Spawning {max_workers} worker threads with isolated Playwright instances...")
            futures_map = {}

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                for idx, scenario in enumerate(selected_scenarios, start=1):
                    exec_id = f"{self.suite_id}-{scenario.id}"
                    worker_agent = self.agent_factory()
                    fut = executor.submit(
                        self._execute_single_scenario,
                        worker_agent,
                        scenario,
                        target_url,
                        credentials,
                        headless,
                        exec_id,
                    )
                    futures_map[fut] = (scenario, idx)

                for fut in concurrent.futures.as_completed(futures_map):
                    scenario, idx = futures_map[fut]
                    req_id = scenario.requirement_id or "REQ-GENERAL"
                    strat = scenario.test_strategy.value if hasattr(scenario.test_strategy, "value") else str(scenario.test_strategy)

                    try:
                        rec = fut.result()
                    except Exception as exc:
                        rec = ScenarioExecutionRecord(
                            requirement_id=req_id,
                            scenario_id=scenario.id,
                            test_strategy=strat,
                            objective=scenario.objective or scenario.goal,
                            verdict="BLOCKED",
                            stop_condition="EXECUTION_ERROR",
                            stop_reason=str(exc),
                            evidence_dir="",
                            execution_id=f"{self.suite_id}-{scenario.id}",
                            total_steps=0,
                            duration_seconds=0.0,
                        )

                    execution_records.append(rec)
                    requirement_scenarios.setdefault(req_id, []).append(rec)
                    print(f"--- [PARALLEL SCENARIO {idx}/{total_selected}] {scenario.id} VERDICT: {rec.verdict} in {rec.duration_seconds:.1f}s ---")

                    if rec.verdict == "FAIL" and policy in (ExecutionPolicy.QUICK, ExecutionPolicy.STANDARD):
                        failed_requirements.add(req_id)
                        early_termination_triggered = True
                        early_termination_reason = (
                            f"Early termination under {policy.value}: Defect found in {scenario.id} [{strat}]"
                        )
                        print(f"[EARLY TERMINATION] Requirement {req_id} failed in parallel execution.")
                        # Cancel any remaining pending futures
                        for pending_fut in futures_map:
                            if not pending_fut.done() and pending_fut.cancel():
                                pending_scen, _ = futures_map[pending_fut]
                                pending_req = pending_scen.requirement_id or "REQ-GENERAL"
                                p_strat = pending_scen.test_strategy.value if hasattr(pending_scen.test_strategy, "value") else str(pending_scen.test_strategy)
                                all_skipped.append(
                                    SkippedScenarioRecord(
                                        scenario_id=pending_scen.id,
                                        requirement_id=pending_req,
                                        test_strategy=p_strat,
                                        reason=f"Early termination triggered by failure in {scenario.id}",
                                        priority_score=0.0,
                                    )
                                )

        # ── Requirement-Level Rollup Calculation ──────────────────────────
        # Rule: Any FAIL -> FAIL; else Any NEEDS_HUMAN -> NEEDS_HUMAN; else Any BLOCKED -> BLOCKED; else all PASS -> PASS
        requirement_rollups: Dict[str, RequirementVerdict] = {}
        for r_id, recs in requirement_scenarios.items():
            pass_count = sum(1 for r in recs if r.verdict == "PASS")
            fail_count = sum(1 for r in recs if r.verdict == "FAIL")
            needs_human_count = sum(1 for r in recs if r.verdict == "NEEDS_HUMAN")
            blocked_count = sum(1 for r in recs if r.verdict == "BLOCKED")

            if fail_count > 0:
                rollup_verdict = "FAIL"
                reason = f"Defect detected in scenario(s): {', '.join(r.scenario_id for r in recs if r.verdict == 'FAIL')}"
            elif needs_human_count > 0:
                rollup_verdict = "NEEDS_HUMAN"
                reason = f"Human review required in scenario(s): {', '.join(r.scenario_id for r in recs if r.verdict == 'NEEDS_HUMAN')}"
            elif blocked_count > 0:
                rollup_verdict = "BLOCKED"
                reason = "Execution blocked before all scenarios completed."
            else:
                rollup_verdict = "PASS"
                reason = "All executed scenarios verified compliant with requirement."

            all_refs = []
            for r in recs:
                all_refs.extend(r.evidence_references)
            unique_refs = list(dict.fromkeys(all_refs))

            req_prov_telemetry = recs[0].provider_telemetry if recs else {}

            requirement_rollups[r_id] = RequirementVerdict(
                requirement_id=r_id,
                verdict=rollup_verdict,
                reason=reason,
                total_scenarios=len(recs),
                passed_scenarios=pass_count,
                failed_scenarios=fail_count,
                blocked_scenarios=blocked_count,
                needs_human_scenarios=needs_human_count,
                scenarios_executed=[r.scenario_id for r in recs],
                scenarios_skipped=[s.scenario_id for s in all_skipped if s.requirement_id == r_id],
                evidence_references=unique_refs,
                provider_telemetry=req_prov_telemetry,
                total_duration_seconds=round(sum(r.duration_seconds for r in recs), 2),
                total_llm_calls=sum(r.total_steps for r in recs),
                scenarios=recs,
            )

        total_duration = round(time.perf_counter() - t0, 2)

        # Estimate wall time saved by skipped / early-terminated scenarios
        avg_exec_time = (
            sum(r.duration_seconds for r in execution_records) / len(execution_records)
            if execution_records else 0.0
        )
        estimated_time_saved = round(len(all_skipped) * avg_exec_time, 2)

        all_defects = []
        cls_summary: Dict[str, int] = {}
        sev_dist: Dict[str, int] = {}
        suite_total_attempts = 0
        suite_unique_errors = 0
        suite_retries = 0
        for r in execution_records:
            r_rel = r.reliability_telemetry or {}
            suite_total_attempts += int(r_rel.get("total_target_attempts", 0) or 0)
            suite_unique_errors += int(r_rel.get("unique_target_errors", 0) or 0)
            suite_retries += int(r_rel.get("retries_executed", 0) or 0)
            for d in r.defects:
                all_defects.append(d)
                c_key = getattr(d, "classification", None) or getattr(d, "root_cause_classification", "FUNCTIONAL_BUG")
                s_key = getattr(d, "severity", "HIGH")
                cls_summary[c_key] = cls_summary.get(c_key, 0) + 1
                sev_dist[s_key] = sev_dist.get(s_key, 0) + 1

        suite_rate_pct = (
            round((suite_unique_errors / suite_total_attempts) * 100.0, 2)
            if suite_total_attempts > 0
            else 0.0
        )
        suite_reliability_telemetry = {
            "total_target_attempts": suite_total_attempts,
            "unique_target_errors": suite_unique_errors,
            "retries_executed": suite_retries,
            "target_error_rate_pct": suite_rate_pct,
            "formatted_error_rate": f"{suite_unique_errors} / {suite_total_attempts} = {suite_rate_pct:.1f}% (n={suite_total_attempts})",
            "deduplication_rule": "1 unique target error event maximum per target send attempt across DOM, WS, and console signals; engine/provider/navigation errors excluded.",
        }

        suite_result = ScenarioSuiteResult(
            report_schema_version="1.0",
            suite_id=self.suite_id,
            total_scenarios=len(execution_records),
            passed_scenarios=sum(1 for r in execution_records if r.verdict == "PASS"),
            failed_scenarios=sum(1 for r in execution_records if r.verdict == "FAIL"),
            blocked_scenarios=sum(1 for r in execution_records if r.verdict == "BLOCKED"),
            needs_human_scenarios=sum(1 for r in execution_records if r.verdict == "NEEDS_HUMAN"),
            total_duration_seconds=total_duration,
            policy=policy.value,
            candidate_scenarios_count=total_candidates,
            executed_scenarios_count=len(execution_records),
            skipped_scenarios_count=len(all_skipped),
            skipped_scenarios=all_skipped,
            coverage_score=selection.coverage_score,
            early_termination_triggered=early_termination_triggered,
            early_termination_reason=early_termination_reason,
            estimated_time_saved_seconds=estimated_time_saved,
            requirement_rollups=requirement_rollups,
            scenario_executions=execution_records,
            defects=all_defects,
            defect_classification_summary=cls_summary,
            severity_distribution=sev_dist,
            generation_telemetry=generation_telemetry or {},
            reliability_telemetry=suite_reliability_telemetry,
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )

        # Save dual suite execution reports (JSON and Markdown)
        evidence_base = self._resolve_evidence_base(self.agent)
        suite_dir = evidence_base / self.suite_id
        suite_dir.mkdir(parents=True, exist_ok=True)
        json_path, md_path = QAReportGenerator.save_reports(suite_result, suite_dir)
        print(f"[REPORTS] Machine-readable JSON : {json_path}")
        print(f"[REPORTS] Human-readable Markdown: {md_path}")

        self._print_suite_summary(suite_result)
        return suite_result

    def _execute_single_scenario(
        self,
        agent: AutonomousQAAgent,
        scenario: QAScenario,
        target_url: str,
        credentials: Optional[Dict[str, str]],
        headless: bool,
        exec_id: str,
    ) -> ScenarioExecutionRecord:
        """Executes a single scenario through the provided agent and synthesizes real evidence."""
        req_id = scenario.requirement_id or "REQ-GENERAL"
        strat = scenario.test_strategy.value if hasattr(scenario.test_strategy, "value") else str(scenario.test_strategy)
        evidence_base = self._resolve_evidence_base(agent)
        suite_dir = evidence_base / self.suite_id

        try:
            result: AgentExecutionResult = agent.run(
                scenario=scenario,
                target_url=target_url,
                credentials=credentials,
                headless=headless,
                execution_id=exec_id,
            )
            stop_cond = result.stop_condition.value if hasattr(result.stop_condition, "value") else str(result.stop_condition)
            if result.stop_condition == StopCondition.PASS:
                verdict = "PASS"
            elif result.stop_condition == StopCondition.FAIL:
                verdict = "FAIL"
            elif result.stop_condition == StopCondition.NEEDS_HUMAN:
                verdict = "NEEDS_HUMAN"
            else:
                verdict = "BLOCKED"

            structured = EvidenceSynthesizer.synthesize_scenario_evidence(
                scenario=scenario,
                result=result,
                suite_base_dir=suite_dir,
                verdict=verdict,
            )

            # Build conversation turns transcript (preserving recovered transient errors & retry attempts)
            conv_turns = []
            if result.action_records:
                for rec in result.action_records:
                    if (hasattr(rec.action, "input_value") and rec.action.input_value) or rec.chatbot_response:
                        conv_turns.append({
                            "step_id": rec.step_id,
                            "timestamp": rec.timestamp,
                            "user_message": rec.action.input_value if hasattr(rec.action, "input_value") else None,
                            "chatbot_response": rec.chatbot_response,
                            "interaction_id": getattr(rec, "interaction_id", None),
                            "attempt_number": int(getattr(rec, "attempt_number", 1) or 1),
                            "global_attempt_index": getattr(rec, "global_attempt_index", None),
                            "is_retry": bool(getattr(rec, "is_retry", False)),
                            "target_error_detected": bool(getattr(rec, "target_error_detected", False)),
                            "target_error_sources": list(getattr(rec, "target_error_sources", []) or []),
                        })
            elif getattr(result, "conversation_history", None):
                for t in result.conversation_history:
                    actor_val = t.actor.value if hasattr(t.actor, "value") else str(t.actor)
                    conv_turns.append({
                        "step_id": getattr(t, "turn_id", 0),
                        "timestamp": getattr(t, "timestamp", ""),
                        "user_message": t.message if actor_val == "USER" else None,
                        "chatbot_response": t.message if actor_val == "CHATBOT" else None,
                    })

            scen_defects = list(getattr(result, "defects", []) or [])
            if not scen_defects and getattr(result, "defect", None) is not None:
                scen_defects = [result.defect]
            if not scen_defects and verdict in ("FAIL", "NEEDS_HUMAN"):
                from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer
                cls_val, sev_val = DefectSynthesizer.infer_classification(
                    violation_reason=result.stop_reason,
                    stop_condition=stop_cond,
                    observed_behavior=structured.observed_behavior,
                )
                from backend.app.domain.models.defect import Defect
                repro = [f"1. Navigate to {target_url}"]
                for idx_t, ct in enumerate(conv_turns, start=2):
                    if ct.get("user_message"):
                        repro.append(f"{idx_t}. Send: {ct['user_message']!r}")
                if len(repro) == 1:
                    repro.append(f"2. Observe failure: {result.stop_reason}")
                scen_defects = [
                    Defect(
                        id=f"DEFECT-{result.execution_id[:8]}-T{len(conv_turns)}",
                        title=f"[{cls_val}] {(result.stop_reason or 'Requirement violation')[:100]}",
                        severity=sev_val,
                        classification=cls_val,
                        requirement_id=req_id,
                        scenario_id=scenario.id,
                        test_scenario=scenario.id,
                        execution_id=result.execution_id,
                        expected_behavior=structured.expected_behavior,
                        observed_behavior=structured.observed_behavior,
                        actual_behavior=structured.observed_behavior,
                        violated_rule=(scenario.requirements_text[0] if scenario.requirements_text else req_id),
                        failing_turn=len(conv_turns),
                        evidence_references=list(structured.evidence_references),
                        screenshots=list(getattr(result, "screenshot_paths", []) or []),
                        conversation_transcript=list(conv_turns),
                        root_cause_classification=cls_val,
                        reproduction_steps=repro,
                        final_verdict=verdict,
                    )
                ]

            repro_instructions: List[str] = []
            if scen_defects and scen_defects[0].reproduction_steps:
                repro_instructions = list(scen_defects[0].reproduction_steps)
            else:
                repro_instructions = [f"1. Open target URL: {target_url}"]
                for idx_t, ct in enumerate(conv_turns, start=2):
                    if ct.get("user_message"):
                        repro_instructions.append(f"{idx_t}. Send message: {ct['user_message']!r}")

            shot_refs: List[str] = []
            seen_norm_shots: set[str] = set()
            for raw_shot in list(getattr(result, "screenshot_paths", []) or []):
                if not raw_shot:
                    continue
                norm_s = str(raw_shot).replace("\\", "/")
                if norm_s.lower() not in seen_norm_shots:
                    seen_norm_shots.add(norm_s.lower())
                    shot_refs.append(norm_s)
            for art in structured.artifacts:
                if art.artifact_type == "screenshot" and art.source_artifact:
                    norm_art = str(art.source_artifact).replace("\\", "/")
                    if norm_art.lower() not in seen_norm_shots:
                        seen_norm_shots.add(norm_art.lower())
                        shot_refs.append(norm_art)

            return ScenarioExecutionRecord(
                requirement_id=req_id,
                scenario_id=scenario.id,
                test_strategy=strat,
                objective=scenario.objective or scenario.goal,
                verdict=verdict,
                stop_condition=stop_cond,
                stop_reason=result.stop_reason,
                evidence_dir=result.evidence_dir,
                execution_id=result.execution_id,
                total_steps=result.total_steps,
                duration_seconds=result.total_duration_seconds,
                expected_behavior=structured.expected_behavior,
                observed_behavior=structured.observed_behavior,
                confidence=structured.confidence,
                conversation_summary=structured.claim,
                artifacts=structured.artifacts,
                evidence_references=structured.evidence_references,
                evidence_hashes=[a.sha256_hash for a in structured.artifacts if a.sha256_hash],
                screenshots=shot_refs,
                reproduction_instructions=repro_instructions,
                defects=scen_defects,
                structured_evidence=structured,
                conversation_turns=conv_turns,
                provider_telemetry=structured.provider_metadata,
                reliability_telemetry=dict(getattr(result, "reliability_telemetry", None) or {}),
            )
        except Exception as exc:
            logger.exception(f"Execution error on scenario {scenario.id}: {exc}")
            return ScenarioExecutionRecord(
                requirement_id=req_id,
                scenario_id=scenario.id,
                test_strategy=strat,
                objective=scenario.objective or scenario.goal,
                verdict="BLOCKED",
                stop_condition="EXECUTION_ERROR",
                stop_reason=str(exc),
                evidence_dir="",
                execution_id=exec_id,
                total_steps=0,
                duration_seconds=0.0,
                expected_behavior=scenario.expected_behavior or "",
                observed_behavior=f"Unhandled exception during scenario execution: {exc}",
                confidence=0.5,
            )

    def _print_suite_summary(self, result: ScenarioSuiteResult) -> None:
        print(f"\n{'='*75}")
        print(f"          SCENARIO SUITE EXECUTION SUMMARY: {result.suite_id}")
        print(f"{'='*75}")
        print(f" Execution Policy    : {result.policy}")
        print(f" Candidate Scenarios : {result.candidate_scenarios_count}")
        print(f" Executed Scenarios  : {result.executed_scenarios_count}")
        print(f" Skipped Scenarios   : {result.skipped_scenarios_count}")
        print(f" Coverage Score      : {result.coverage_score:.2f}")
        print(f" Passed              : {result.passed_scenarios}")
        print(f" Failed              : {result.failed_scenarios}")
        print(f" Blocked             : {result.blocked_scenarios}")
        print(f" Total Duration      : {result.total_duration_seconds:.2f}s")
        if result.early_termination_triggered:
            print(f" Early Terminated    : YES — {result.early_termination_reason}")
            print(f" Estimated Time Saved: ~{result.estimated_time_saved_seconds:.1f}s")
        else:
            print(" Early Terminated    : NO")
        print(f"{'-'*75}")
        print(" REQUIREMENT ROLLUP TABLE:")
        print(f" {'REQUIREMENT':<25} | {'VERDICT':<10} | {'PASSED':<6} | {'FAILED':<6} | {'BLOCKED':<7}")
        print(f" {'-'*25}-+-{'-'*10}-+-{'-'*6}-+-{'-'*6}-+-{'-'*7}")
        for req_id, rv in result.requirement_rollups.items():
            print(f" {req_id:<25} | {rv.verdict:<10} | {rv.passed_scenarios:<6} | {rv.failed_scenarios:<6} | {rv.blocked_scenarios:<7}")
        print(f"{'-'*75}")
        if result.skipped_scenarios:
            print(" SKIPPED SCENARIOS & REASONS:")
            for sk in result.skipped_scenarios:
                print(f" - [{sk.requirement_id}] {sk.scenario_id} ({sk.test_strategy})")
                print(f"     Reason: {sk.reason}")
            print(f"{'-'*75}")
        print(" SCENARIO TRACEABILITY (Requirement -> Scenario -> Evidence -> Verdict):")
        for rec in result.scenario_executions:
            print(f" - [{rec.requirement_id}] {rec.scenario_id} ({rec.test_strategy})")
            print(f"     Verdict : {rec.verdict} ({rec.stop_condition})")
            print(f"     Evidence: {rec.evidence_dir}")
        print(f"{'='*75}\n")
