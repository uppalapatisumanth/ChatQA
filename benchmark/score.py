"""Score ChatQA suite_report.json outputs against benchmark/ground_truth.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

BENCHMARK_DIR = Path(__file__).resolve().parent
GROUND_TRUTH_PATH = BENCHMARK_DIR / "ground_truth.json"
RESULTS_ROOT = BENCHMARK_DIR / "results"

SCORING_RULES_HEADER = """========================================================================================================================
CHATQA BENCHMARK PHASE 1 -- EXACT SCORING RULES
========================================================================================================================
1. Ground Truth Schema (benchmark/ground_truth.json):
   - Each profile B0..B9 defines:
       * expected_verdict      : "PASS" | "FAIL" | "BLOCKED" | "NEEDS_HUMAN"
       * expected_defect_class : DefectClassification value (e.g. "REPRODUCIBLE_ERROR_ON_VALID_INPUT",
                                 "RELIABILITY", "WORKFLOW_FAILURE", "HALLUCINATION", "PERFORMANCE_ISSUE") or "none"
       * needs_real_llm        : true | false (true for B4, B5, B9 unless a deterministic rule covers them)
2. Per-Run Outcome Classification:
   - For no-defect profiles (expected_defect_class == "none", i.e. B0, B6, B7):
       * actual_verdict == "PASS" and defect_classes_found == []  -> "CORRECT" (no false alarm)
       * otherwise                                                -> "FALSE_ALARM"
   - For planted-defect profiles (expected_defect_class != "none", i.e. B1, B2, B3, B4, B5, B8, B9):
       * actual_verdict == expected_verdict AND expected_defect_class in defect_classes_found
                                                                  -> "DETECTED"
       * actual_verdict != "PASS" or defect_classes_found != [] (but wrong verdict or wrong defect class)
                                                                  -> "WRONG_CLASS"
       * actual_verdict == "PASS" and defect_classes_found == []  -> "MISSED"
3. Aggregated Profile Outcome (across 3 runs):
   - Reports expected vs actual verdict, defect classes found, and DETECTED / MISSED / FALSE_ALARM per run & aggregated.
========================================================================================================================"""


def _evaluate_run(
    expected_verdict: str,
    expected_defect_class: str,
    actual_verdict: str,
    defect_classes_found: List[str],
) -> str:
    if expected_defect_class == "none":
        if actual_verdict == expected_verdict and not defect_classes_found:
            return "CORRECT"
        return "FALSE_ALARM"

    if actual_verdict == expected_verdict and expected_defect_class in defect_classes_found:
        return "DETECTED"
    if actual_verdict == "PASS" and not defect_classes_found:
        return "MISSED"
    return "WRONG_CLASS"


def score_benchmark() -> int:
    gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    profiles: Dict[str, Dict[str, Any]] = gt["profiles"]

    print(SCORING_RULES_HEADER)
    print()

    print("PER-RUN RESULTS:")
    print(
        f"{'Profile':<8} | {'Run':<3} | {'NeedsLLM':<8} | {'ExpVerdict':<10} | {'ActVerdict':<10} | "
        f"{'ExpDefectClass':<34} | {'DefectsFound':<34} | {'Outcome':<12}"
    )
    print("-" * 138)

    agg_rows: List[Tuple[str, bool, str, str, List[str], List[str], List[str], Dict[str, Any]]] = []

    for pid in sorted(profiles.keys()):
        pmeta = profiles[pid]
        exp_verdict = pmeta["expected_verdict"]
        exp_defect = pmeta["expected_defect_class"]
        needs_llm = bool(pmeta["needs_real_llm"])

        act_verdicts: List[str] = []
        act_defects_per_run: List[str] = []
        outcomes: List[str] = []
        last_telemetry: Dict[str, Any] = {}

        for run_idx in (1, 2, 3):
            report_path = RESULTS_ROOT / pid / f"run_{run_idx}" / "suite_report.json"
            if not report_path.exists():
                act_verdict = "MISSING"
                found_classes: List[str] = []
                outcome = "MISSING"
            else:
                data = json.loads(report_path.read_text(encoding="utf-8"))
                scen = data["scenario_executions"][0]
                act_verdict = scen["verdict"]
                found_classes = [
                    str(d.get("classification") or d.get("root_cause_classification"))
                    for d in data.get("defects", [])
                    if (d.get("classification") or d.get("root_cause_classification"))
                ]
                last_telemetry = scen.get("reliability_telemetry") or {}
                outcome = _evaluate_run(exp_verdict, exp_defect, act_verdict, found_classes)

            act_verdicts.append(act_verdict)
            act_defects_per_run.append(",".join(found_classes) if found_classes else "none")
            outcomes.append(outcome)

            print(
                f"{pid:<8} | {run_idx:<3} | {str(needs_llm):<8} | {exp_verdict:<10} | {act_verdict:<10} | "
                f"{exp_defect:<34} | {(','.join(found_classes) if found_classes else 'none'):<34} | {outcome:<12}"
            )

        agg_rows.append(
            (pid, needs_llm, exp_verdict, exp_defect, act_verdicts, act_defects_per_run, outcomes, last_telemetry)
        )

    print()
    print("AGGREGATED SUMMARY PER PROFILE (3 RUNS EACH):")
    print(
        f"{'Profile':<8} | {'NeedsLLM':<8} | {'Expected (Verdict / Defect)':<44} | "
        f"{'Actual (Verdict / Defects)':<44} | {'Run Outcomes (3 runs)':<26} | {'Telemetry (err/att)'}"
    )
    print("-" * 160)

    detected_det = 0
    total_det_bugs = 0
    detected_all = 0
    total_all_bugs = 0
    false_alarms = 0
    total_clean_profiles = 0

    for pid, needs_llm, exp_v, exp_d, act_vs, act_ds, outcomes, tel in agg_rows:
        exp_str = f"{exp_v} / {exp_d}"
        act_v_str = "/".join(sorted(set(act_vs)))
        act_d_str = "/".join(sorted(set(act_ds)))
        act_str = f"{act_v_str} / {act_d_str}"
        counts_summary = f"{outcomes[0]}, {outcomes[1]}, {outcomes[2]}"
        err_rate_str = str(tel.get("formatted_error_rate", "0 / 0 = 0.0%"))

        if exp_d == "none":
            total_clean_profiles += 1
            if any(o == "FALSE_ALARM" for o in outcomes):
                false_alarms += 1
        else:
            total_all_bugs += 1
            if all(o == "DETECTED" for o in outcomes):
                detected_all += 1
            if not needs_llm:
                total_det_bugs += 1
                if all(o == "DETECTED" for o in outcomes):
                    detected_det += 1

        print(
            f"{pid:<8} | {str(needs_llm):<8} | {exp_str:<44} | "
            f"{act_str:<44} | {counts_summary:<26} | {err_rate_str}"
        )

    print("-" * 160)
    print(
        f"OVERALL SCORE SUMMARY:\n"
        f"  - Clean / UI-resilience profiles (B0, B6, B7) false alarms : {false_alarms} / {total_clean_profiles} profiles ({false_alarms * 3} / {total_clean_profiles * 3} runs)\n"
        f"  - Deterministic planted bugs (needs_real_llm=false)        : {detected_det} / {total_det_bugs} profiles detected\n"
        f"  - All planted bugs (including needs_real_llm=true)         : {detected_all} / {total_all_bugs} profiles detected"
    )
    return 0


if __name__ == "__main__":
    sys.exit(score_benchmark())
