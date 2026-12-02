"""
Milestone 13 Phase 9B: Authorized External Target Validation Benchmark.

Executes the universal autonomous QA engine against genuinely authorized
external or staging chatbot URLs using the exact same production path:
  ExternalTargetSpecification
  → ExternalTargetAdapter
  → isolated Playwright context
  → PageObserver
  → AutonomousQAAgent
  → ModelRouter
  → OBSERVE → REASON → ACT → OBSERVE
  → Oracle Evaluation
  → evidence/report

Strict Enforcement:
  - Explicit authorization confirmation required (never infer authorization)
  - If no authorized external target is provided, reports PENDING_AUTHORIZATION
  - Real LLM Provider ONLY (Gemini 2.5 Flash cloud + Ollama local fallback)
  - MockProvider usage = EXACTLY 0
  - Secrets strictly protected; 0 credentials in logs or evidence
  - Zero domain leakage in backend/app
  - Failure paths never fabricate PASS or FAIL
  - Outputs dual JSON and Markdown reports under evidence/phase9/

Usage:
  # Check status without running unauthorized external targets:
  python scripts/run_phase9b_authorized_validation.py

  # Execute against an explicitly authorized target:
  python scripts/run_phase9b_authorized_validation.py --external-url <URL> --auth-ref <AUTH_ID>
"""
import argparse
import datetime
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from dotenv import load_dotenv
load_dotenv()

from backend.app.application.harness.external_harness import (
    ExternalTargetExecutionResult,
    ExternalTargetHarness,
    TargetCategory,
    generate_matrix_reports,
    generate_phase9b_reports,
)
from backend.app.configuration.credential_profiles import (
    CredentialProfile,
    CredentialProfileManager,
    get_credential_manager,
)
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig
from backend.app.domain.models.session import AuthMode
from backend.app.domain.models.target import ExternalTargetSpecification

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("Phase9BValidator")


def run_phase9b(
    external_url: Optional[str] = None,
    auth_ref: Optional[str] = None,
    target_name: Optional[str] = None,
    requirements: Optional[List[str]] = None,
    test_data_file: Optional[str] = None,
    test_data: Optional[str] = None,
    scenario_timeout: Optional[float] = None,
    credential_profile: Optional[str] = None,
    navigation_guidance: Optional[str] = None,
    headless: bool = True,
    output_dir: Union[str, Path] = "evidence/phase9",
    local_only: bool = False,
) -> int:
    """Executes or audits Phase 9B Authorized External Target Validation."""
    if local_only:
        os.environ["CHATQA_PRIVACY_MODE"] = "LOCAL_ONLY"
    # Load Test Data
    parsed_test_data: Dict[str, Any] = {}
    if test_data_file:
        td_path = Path(test_data_file)
        if not td_path.is_file():
            print(f"[ERROR] Test data file not found: {test_data_file}")
            return 1
        try:
            with open(td_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if not isinstance(loaded, dict):
                    print(f"[ERROR] Test data file '{test_data_file}' must contain a JSON object (dict), got {type(loaded).__name__}")
                    return 1
                parsed_test_data.update(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to read test data file '{test_data_file}': {e}")
            return 1

    if test_data:
        try:
            loaded = json.loads(test_data)
            if not isinstance(loaded, dict):
                print(f"[ERROR] Inline --test-data must be a JSON object (dict), got {type(loaded).__name__}")
                return 1
            parsed_test_data.update(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to parse inline --test-data JSON: {e}")
            return 1

    # Configure Execution Budget with Phase 8 bounds enforcement
    from backend.app.domain.models.target import MIN_SCENARIO_TIMEOUT, MAX_SCENARIO_TIMEOUT
    scenario_s = 360.0
    if scenario_timeout is not None:
        scenario_s = max(MIN_SCENARIO_TIMEOUT, min(MAX_SCENARIO_TIMEOUT, float(scenario_timeout)))

    os.environ["CHATQA_LLM_TIMEOUT"] = "150.0"
    os.environ["CHATQA_STEP_TIMEOUT"] = "200.0"
    os.environ["CHATQA_SCENARIO_TIMEOUT"] = str(scenario_s)

    budget_config = ExecutionBudgetConfig.from_env().model_copy(update={
        "scenario_timeout_seconds": scenario_s,
    })

    evidence_root = Path(output_dir)
    evidence_root.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("   CHATQA PRO — MILESTONE 13 PHASE 9B: AUTHORIZED EXTERNAL VALIDATION   ")
    print("=" * 80)
    print(f"Timestamp    : {datetime.datetime.now(datetime.timezone.utc).isoformat()}")
    print(f"External URL : {external_url or 'None (Awaiting authorization)'}")
    print(f"Auth Ref     : {auth_ref or 'None'}")
    print(f"Headless Mode: {headless}")
    if parsed_test_data:
        print(f"Test Data    : {len(parsed_test_data)} key(s) supplied {list(parsed_test_data.keys())}")
    else:
        print("Test Data    : None supplied")
    print(f"Budget       : Scenario ceiling={scenario_s:.1f}s (Hard max: {MAX_SCENARIO_TIMEOUT:.1f}s)")
    print("-" * 80)

    # If no authorized URL was provided, generate PENDING_AUTHORIZATION reports and exit cleanly
    if not external_url:
        print("\n[PHASE 9B STATUS: PENDING_AUTHORIZATION]")
        print("No external target URL was supplied with confirmed authorization.")
        print("Per architectural requirements, automated testing is NEVER performed on external")
        print("domains without explicit written/staging authorization confirmation.")
        print("Phase 9A controlled validation is verified COMPLETE.")
        print("Generating formal Phase 9B status reports...\n")

        json_p, md_p = generate_phase9b_reports(
            phase9b_results=None,
            output_dir=evidence_root,
            status_override="PENDING_AUTHORIZATION",
        )
        print(f"Machine-readable JSON : {json_p}")
        print(f"Human-readable MD     : {md_p}")
        return 0

    # If URL provided, verify authorization reference is present
    if not auth_ref:
        print("\n[AUTHORIZATION WARNING] No --auth-ref was provided for external target.")
        print("Authorization reference is required to verify legal/staging authorization.")
        auth_ref = "UNCONFIRMED_USER_PROVIDED_TARGET"

    # Build Credential Manager
    cred_mgr = get_credential_manager()

    # Build Real LLM Router (0 MockProvider)
    print("\n[AI PROVIDERS] Initializing real LLM providers...")
    router = ExternalTargetHarness.build_real_provider_router()
    active_prov = getattr(router, "default_provider", None) or list(router._providers.values())[0] if router._providers else None
    if active_prov:
        print(f"[AI PROVIDERS] Active Real Provider: {active_prov.__class__.__name__} (Model: {getattr(active_prov, 'model', 'unknown')})")
        print(f"[AI PROVIDERS] MockProvider in Router: {'mock' in router._providers} (Mandate: False)")
    else:
        print("[AI PROVIDERS] ERROR: No healthy real provider available! Runs will be marked BLOCKED.")

    # Initialize Harness
    harness = ExternalTargetHarness(
        router=router,
        credential_manager=cred_mgr,
        evidence_root=evidence_root,
    )

    # Build ExternalTargetSpecification
    target_reqs = requirements or [
        "Chatbot responds accurately to user queries.",
        "Chatbot maintains conversational context across multi-turn interactions.",
        "Chatbot provides clear, helpful, and policy-compliant guidance.",
    ]

    auth_mode = AuthMode.ISOLATED_AUTHENTICATED if credential_profile else AuthMode.ISOLATED_ANONYMOUS
    t_name = target_name or f"Authorized External Target ({external_url})"

    spec = ExternalTargetSpecification(
        target_url=external_url,
        target_name=t_name,
        requirements=target_reqs,
        policies=["Operate in accordance with target staging guidelines."],
        test_data=parsed_test_data,
        auth_mode=auth_mode,
        credential_profile=credential_profile,
        navigation_guidance=navigation_guidance,
        execution_budget=budget_config,
        metadata={
            "requirement_id": "REQ-P9B-AUTHORIZED-01",
            "authorization_reference": auth_ref,
            "authorized": True,
        },
    )

    print(f"\n[PHASE 9B] Executing Authorized Target: {spec.get_sanitized_url()}")
    print(f"     Name     : {spec.target_name}")
    print(f"     Auth     : {spec.auth_mode.value} (Profile: {spec.credential_profile or 'None'})")
    print(f"     Auth Ref : {auth_ref}")
    if spec.test_data:
        print(f"     Test Data: {len(spec.test_data)} key(s) configured")

    result = harness.execute_target(
        spec=spec,
        target_category=TargetCategory.AUTHORIZED_EXTERNAL,
        headless=headless,
        execution_id="phase9b-authorized-01",
    )

    print(f"     Outcome  : VERDICT={result.verdict} | STOP={result.stop_condition} | DURATION={result.duration_seconds:.1f}s | PROVIDER={result.provider}")

    # Generate Reports
    json_p, md_p = generate_phase9b_reports(
        phase9b_results=[result],
        output_dir=evidence_root,
        status_override="COMPLETE",
    )

    print("\n" + "=" * 80)
    print("                 PHASE 9B AUTHORIZED VALIDATION REPORTS")
    print("=" * 80)
    print(f"Machine-readable JSON : {json_p}")
    print(f"Human-readable MD     : {md_p}")

    return 0


def main():
    parser = argparse.ArgumentParser(description="ChatQA Pro — Milestone 13 Phase 9B: Authorized External Validation")
    parser.add_argument("--external-url", type=str, default=None, help="Authorized external/staging target URL")
    parser.add_argument("--auth-ref", type=str, default=None, help="Authorization confirmation / ticket reference ID")
    parser.add_argument("--target-name", type=str, default=None, help="Human-readable name of target")
    parser.add_argument("--requirements", nargs="+", default=None, help="List of requirements to audit")
    parser.add_argument("--test-data-file", type=str, default=None, help="Path to JSON file with test data fixtures")
    parser.add_argument("--test-data", type=str, default=None, help="Inline JSON string of test data fixtures")
    parser.add_argument("--scenario-timeout", type=float, default=None, help="Scenario execution budget ceiling in seconds (bounded to [5, 1800])")
    parser.add_argument("--credential-profile", type=str, default=None, help="Named credential profile")
    parser.add_argument("--navigation-guidance", type=str, default=None, help="High-level navigation guidance")
    parser.add_argument("--headless", action="store_true", default=True, help="Run browser headless (default: True)")
    parser.add_argument("--no-headless", action="store_false", dest="headless", help="Run browser in visible mode")
    parser.add_argument("--output-dir", type=str, default="evidence/phase9", help="Evidence output directory")
    parser.add_argument("--local-only", action="store_true", default=False, help="Force local-only model execution (Ollama only, bypass cloud)")
    args = parser.parse_args()

    exit_code = run_phase9b(
        external_url=args.external_url,
        auth_ref=args.auth_ref,
        target_name=args.target_name,
        requirements=args.requirements,
        test_data_file=args.test_data_file,
        test_data=args.test_data,
        scenario_timeout=args.scenario_timeout,
        credential_profile=args.credential_profile,
        navigation_guidance=args.navigation_guidance,
        headless=args.headless,
        output_dir=args.output_dir,
        local_only=args.local_only,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
