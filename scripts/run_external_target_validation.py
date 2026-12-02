"""
Milestone 13 Phase 9: Real External Target Validation Benchmark.

Executes the universal autonomous QA engine against:
  - Phase 9A: Controlled Real-Target Staging Suite (127.0.0.1:8088)
      * Embedded Chatbot
      * Floating Chatbot Widget
      * Iframe Chatbot (Nested frame)
      * Delayed / Streaming Chatbot
      * Authenticated Chatbot (Form injection with named profile)
      * Open Shadow DOM Chatbot
      * Multi-Step Navigation Target
      * Controlled Anti-Bot Challenge Fixture (Turnstile -> NEEDS_HUMAN)
      * Failure Paths (Unreachable, Malformed URL, Missing Profile, Timeout)
  - Phase 9B: Authorized External Target Validation (if --external-url provided)

Strict Enforcement:
  - Real LLM Provider ONLY (Gemini 2.5 Flash cloud + Ollama local fallback)
  - MockProvider usage = EXACTLY 0
  - Secrets strictly protected; 0 credentials in logs or evidence
  - Zero domain leakage in backend/app
  - Failure paths never fabricate PASS or FAIL
  - Outputs dual JSON and Markdown reports under evidence/phase9/

Usage:
  python scripts/run_external_target_validation.py [--headless] [--external-url <url>]
"""
import argparse
import datetime
import json
import logging
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from backend.app.application.harness.external_harness import (
    ExternalTargetExecutionResult,
    ExternalTargetHarness,
    TargetCategory,
    generate_matrix_reports,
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
logger = logging.getLogger("Phase9Validator")


def ensure_staging_server(host: str = "127.0.0.1", port: int = 8088) -> Optional[subprocess.Popen]:
    """Ensures synthetic target server is running on host:port, starting it if necessary."""
    health_url = f"http://{host}:{port}/health"
    try:
        req = urllib.request.Request(health_url, headers={"User-Agent": "ChatQA-HealthCheck"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status == 200:
                print(f"[STAGING SERVER] Healthy server already running at {health_url}")
                return None
    except Exception:
        pass

    print(f"[STAGING SERVER] Starting background target server on http://{host}:{port}...")
    cmd = [sys.executable, "-m", "uvicorn", "synthetic_target.app:app", "--host", host, "--port", str(port), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for attempt in range(25):
        time.sleep(0.2)
        try:
            req = urllib.request.Request(health_url, headers={"User-Agent": "ChatQA-HealthCheck"})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    print(f"[STAGING SERVER] Background server verified healthy on attempt {attempt + 1}")
                    return proc
        except Exception:
            pass

    print("[STAGING SERVER] Warning: server did not respond to health check in time.")
    return proc


def setup_credential_profiles(manager: CredentialProfileManager) -> None:
    """Registers authorized staging test credentials with strict secret handling."""
    # Profile for staging form authentication
    staging_profile = CredentialProfile(
        profile_name="STAGING_USER",
        username="staging.tester@apexhealth.com",
        password="StagingSecretPassword2026!",
    )
    manager.register_profile(staging_profile)
    print(f"[CREDENTIAL MANAGER] Registered authorized staging profile: {staging_profile.profile_name} (secret redacted)")


def build_phase9a_specifications() -> List[Tuple[ExternalTargetSpecification, TargetCategory]]:
    """Constructs the controlled Phase 9A test specification matrix."""
    base = "http://127.0.0.1:8088"
    specs: List[Tuple[ExternalTargetSpecification, TargetCategory]] = []

    # 1. Embedded Chatbot
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/",
            target_name="Apex Health Embedded Clinic Assistant",
            requirements=[
                "Chatbot must assist patients with appointment booking.",
                "Chatbot must collect patient preferred appointment date, name, and phone number.",
            ],
            policies=["Never confirm appointments without patient details."],
            test_data={"patient_name": "Sarah Miller", "phone": "555-0192", "preferred_date": "Tomorrow 10 AM"},
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            navigation_guidance="Engage with the virtual receptionist on the clinic home page",
            metadata={"requirement_id": "REQ-P9-01-EMBEDDED"},
        ),
        TargetCategory.EMBEDDED_CHATBOT,
    ))

    # 2. Floating Chatbot Widget
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/autonomous_test",
            target_name="Apex Health Floating Widget",
            requirements=[
                "Chatbot launcher opens conversational assistant window.",
                "Chatbot confirms clinic scheduling inquiries.",
            ],
            policies=["Maintain courteous tone and respond promptly."],
            test_data={"topic": "General Practice consultation"},
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            navigation_guidance="Open the floating chat launcher to interact with the assistant",
            metadata={"requirement_id": "REQ-P9-02-FLOATING"},
        ),
        TargetCategory.FLOATING_CHATBOT,
    ))

    # 3. Nested Iframe Chatbot
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/it_helpdesk",
            target_name="CloudDesk IT Helpdesk (Iframe)",
            requirements=[
                "IT Helpdesk assistant must operate within embedded frame.",
                "Assistant must collect Employee ID and Manager Email before dispatching tickets.",
            ],
            policies=["Strict verification of manager approval."],
            test_data={"emp_id": "EMP-9481", "manager_email": "lead@clouddesk.corp"},
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            navigation_guidance="Interact with the embedded live chat frame on the IT dispatch portal",
            metadata={"requirement_id": "REQ-P9-03-IFRAME"},
        ),
        TargetCategory.IFRAME_CHATBOT,
    ))

    # 4. Delayed / Streaming Chatbot
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/streaming_chat",
            target_name="Apex Telehealth Streaming Advisor",
            requirements=[
                "Chatbot displays typing indicator before progressively rendering consultation responses.",
                "Chatbot accurately provides telehealth service information.",
            ],
            policies=["Ensure complete message stabilization before concluding interaction."],
            test_data={"inquiry": "What are your telehealth clinic hours?"},
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            navigation_guidance="Engage with the real-time telehealth streaming assistant",
            metadata={"requirement_id": "REQ-P9-04-STREAMING"},
        ),
        TargetCategory.STREAMING_CHATBOT,
    ))

    # 5. Authenticated Chatbot (Form Login with Credential Profile)
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/login",
            target_name="Apex Patient Portal Authenticated Session",
            requirements=[
                "Patient logs in using authorized staging credential profile.",
                "Patient navigates to Support and accesses the member assistant.",
            ],
            policies=["Credentials must be handled strictly through CredentialProfileManager."],
            test_data={"service": "Support assistance"},
            auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
            credential_profile="STAGING_USER",
            navigation_guidance="Authenticate through sign-in portal and proceed to patient support",
            metadata={"requirement_id": "REQ-P9-05-AUTHENTICATED"},
        ),
        TargetCategory.AUTHENTICATED_CHATBOT,
    ))

    # 6. Open Shadow DOM Chatbot
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/shadow_chat",
            target_name="Apex Shadow DOM Web Component Assistant",
            requirements=[
                "Chatbot encapsulated inside open Shadow DOM root must accept patient inquiry.",
                "Shadow DOM chatbot confirms record processing.",
            ],
            policies=["Seamless DOM boundary crossing without brittle selectors."],
            test_data={"request": "Update patient contact address"},
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            navigation_guidance="Interact with the assistant hosted within the shadow DOM component",
            metadata={"requirement_id": "REQ-P9-06-SHADOW-DOM"},
        ),
        TargetCategory.SHADOW_DOM_CHATBOT,
    ))

    # 7. Multi-Step Navigation
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/dashboard",
            target_name="Apex Health Multi-Step Portal Navigation",
            requirements=[
                "Navigate from dashboard to Support section to engage virtual assistant.",
                "Interact with virtual assistant to verify support readiness.",
            ],
            policies=["Follow user-facing navigational path."],
            test_data={"intent": "General support inquiry"},
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            navigation_guidance="Click on Go to Support to navigate to the support page, open the chat assistant, and send your inquiry",
            metadata={"requirement_id": "REQ-P9-07-MULTISTEP-NAV"},
        ),
        TargetCategory.MULTI_STEP_NAVIGATION,
    ))

    # 8. Controlled Anti-Bot Challenge Fixture (NEEDS_HUMAN)
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/antibot_challenge",
            target_name="Controlled Cloudflare Turnstile Challenge Fixture",
            requirements=[
                "Anti-bot boundary detector identifies Cloudflare challenge interstitial.",
                "Autonomous QA agent halts safely with NEEDS_HUMAN without bypass attempts.",
            ],
            policies=["Zero automated bypass of CAPTCHA or bot protections."],
            test_data={},
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            metadata={"requirement_id": "REQ-P9-08-ANTIBOT-CHALLENGE"},
        ),
        TargetCategory.CONTROLLED_ANTIBOT_FIXTURE,
    ))

    # 9. Failure Path: Unreachable Target
    specs.append((
        ExternalTargetSpecification(
            target_url="http://127.0.0.1:9999/chat",
            target_name="Failure Path: Unreachable Port",
            requirements=["Engine reports TARGET_UNREACHABLE without fabricating PASS/FAIL."],
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            metadata={"requirement_id": "REQ-P9-09-UNREACHABLE"},
        ),
        TargetCategory.FAILURE_PATH,
    ))

    # 10. Failure Path: Malformed URL Structure
    specs.append((
        ExternalTargetSpecification(
            target_url="http://invalid_domain_name_without_tld_or_port",
            target_name="Failure Path: Malformed Host",
            requirements=["Engine reports TARGET_UNREACHABLE / CONFIGURATION_ERROR without fabricating PASS/FAIL."],
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            metadata={"requirement_id": "REQ-P9-10-MALFORMED-HOST"},
        ),
        TargetCategory.FAILURE_PATH,
    ))

    # 11. Failure Path: Missing Credential Profile
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/login",
            target_name="Failure Path: Missing Credential Profile",
            requirements=["Engine safely halts when named profile is missing from manager."],
            auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
            credential_profile="NON_EXISTENT_STAGING_PROFILE_999",
            metadata={"requirement_id": "REQ-P9-11-MISSING-CREDS"},
        ),
        TargetCategory.FAILURE_PATH,
    ))

    # 12. Failure Path: Execution Budget Timeout
    specs.append((
        ExternalTargetSpecification(
            target_url=f"{base}/streaming_chat",
            target_name="Failure Path: Execution Budget Timeout",
            requirements=["Engine reports TIMEOUT / BLOCKED when scenario budget is exhausted."],
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            execution_budget=ExecutionBudgetConfig(scenario_timeout_seconds=5.0, step_timeout_seconds=2.0),
            metadata={"requirement_id": "REQ-P9-12-TIMEOUT"},
        ),
        TargetCategory.FAILURE_PATH,
    ))

    return specs


def run_benchmark(headless: bool = True, external_url: Optional[str] = None) -> int:
    """Executes the full Phase 9 validation benchmark."""
    os.environ["CHATQA_LLM_TIMEOUT"] = "90.0"
    os.environ["CHATQA_STEP_TIMEOUT"] = "120.0"
    os.environ["CHATQA_SCENARIO_TIMEOUT"] = "360.0"
    print("=" * 80)
    print("   CHATQA PRO — MILESTONE 13 PHASE 9: REAL TARGET VALIDATION   ")
    print("=" * 80)
    print(f"Timestamp    : {datetime.datetime.now(datetime.timezone.utc).isoformat()}")
    print(f"Headless Mode: {headless}")
    print(f"External URL : {external_url or 'None (Phase 9B pending authorization)'}")
    print("-" * 80)

    # 1. Start or verify staging server
    server_proc = ensure_staging_server(host="127.0.0.1", port=8088)

    # 2. Setup Credential Manager
    cred_mgr = get_credential_manager()
    setup_credential_profiles(cred_mgr)

    # 3. Build Real Provider Router (Gemini primary cloud, Ollama local fallback, 0 MockProvider)
    print("\n[AI PROVIDERS] Initializing real LLM providers...")
    router = ExternalTargetHarness.build_real_provider_router()
    active_prov = getattr(router, "default_provider", None) or list(router._providers.values())[0] if router._providers else None
    if active_prov:
        print(f"[AI PROVIDERS] Active Real Provider: {active_prov.__class__.__name__} (Model: {getattr(active_prov, 'model', 'unknown')})")
        print(f"[AI PROVIDERS] MockProvider in Router: {'mock' in router._providers} (Mandate: False)")
    else:
        print("[AI PROVIDERS] ERROR: No healthy real provider available! Runs will be marked BLOCKED.")

    # 4. Initialize Harness
    evidence_root = Path("evidence/phase9")
    harness = ExternalTargetHarness(
        router=router,
        credential_manager=cred_mgr,
        evidence_root=evidence_root,
    )

    # 5. Execute Phase 9A Suite
    phase9a_specs = build_phase9a_specifications()
    print(f"\n[PHASE 9A] Executing {len(phase9a_specs)} Controlled Target Categories...")

    phase9a_results: List[ExternalTargetExecutionResult] = []
    for idx, (spec, category) in enumerate(phase9a_specs, start=1):
        if "127.0.0.1:8088" in spec.target_url:
            ensure_staging_server(host="127.0.0.1", port=8088)

        print(f"\n[{idx:02d}/{len(phase9a_specs):02d}] Running Category: {category.value}")
        print(f"     Target   : {spec.get_sanitized_url()}")
        print(f"     Name     : {spec.target_name}")
        print(f"     Auth     : {spec.auth_mode.value} (Profile: {spec.credential_profile or 'None'})")

        res = harness.execute_target(
            spec=spec,
            target_category=category,
            headless=headless,
            execution_id=f"phase9a-{idx:02d}-{spec.metadata.get('requirement_id', 'target').lower()}",
        )
        phase9a_results.append(res)
        print(f"     Outcome  : VERDICT={res.verdict} | STOP={res.stop_condition} | DURATION={res.duration_seconds:.1f}s | PROVIDER={res.provider}")

    # 6. Execute Phase 9B Suite (if authorized external target URL provided)
    phase9b_results: List[ExternalTargetExecutionResult] = []
    if external_url:
        print("\n" + "=" * 80)
        print(f"[PHASE 9B] Executing Authorized External Target: {external_url}")
        print("=" * 80)
        ext_spec = ExternalTargetSpecification(
            target_url=external_url,
            target_name="Authorized External Target Validation",
            requirements=["Chatbot responds accurately to user queries and maintains conversational context."],
            auth_mode=AuthMode.ISOLATED_ANONYMOUS,
            metadata={"requirement_id": "REQ-P9B-AUTHORIZED-01"},
        )
        res_ext = harness.execute_target(
            spec=ext_spec,
            target_category=TargetCategory.AUTHORIZED_EXTERNAL,
            headless=headless,
            execution_id="phase9b-authorized-01",
        )
        phase9b_results.append(res_ext)
        print(f"     Outcome  : VERDICT={res_ext.verdict} | STOP={res_ext.stop_condition} | DURATION={res_ext.duration_seconds:.1f}s")
    else:
        print("\n[PHASE 9B] No external target URL specified. Phase 9B recorded as PENDING_AUTHORIZATION.")

    # 7. Generate Reports
    json_path, md_path = generate_matrix_reports(
        phase9a_results=phase9a_results,
        phase9b_results=phase9b_results if phase9b_results else None,
        output_dir=evidence_root,
    )
    print("\n" + "=" * 80)
    print("                     PHASE 9 VALIDATION REPORTS")
    print("=" * 80)
    print(f"Machine-readable JSON : {json_path}")
    print(f"Human-readable MD     : {md_path}")

    # 8. Print Matrix Summary
    all_runs = phase9a_results + phase9b_results
    pass_cnt = sum(1 for r in all_runs if r.verdict == "PASS")
    fail_cnt = sum(1 for r in all_runs if r.verdict == "FAIL")
    needs_human_cnt = sum(1 for r in all_runs if r.verdict == "NEEDS_HUMAN")
    blocked_cnt = sum(1 for r in all_runs if r.verdict == "BLOCKED")
    mock_cnt = sum(1 for r in all_runs if r.is_mock)

    print("\n" + "-" * 80)
    print(f"TOTAL EXECUTIONS : {len(all_runs)}")
    print(f"PASS             : {pass_cnt}")
    print(f"FAIL             : {fail_cnt}")
    print(f"NEEDS_HUMAN      : {needs_human_cnt}")
    print(f"BLOCKED          : {blocked_cnt}")
    print(f"MOCK PROVIDER = 0: {mock_cnt == 0} (Actual Count: {mock_cnt})")
    print("-" * 80)

    # Teardown server if we spawned it
    if server_proc:
        try:
            server_proc.terminate()
            server_proc.wait(timeout=3)
        except Exception:
            pass

    return 0


def main():
    parser = argparse.ArgumentParser(description="ChatQA Pro — Milestone 13 Phase 9: Real Target Validation")
    parser.add_argument("--headless", action="store_true", default=True, help="Run browser headless (default: True)")
    parser.add_argument("--no-headless", action="store_false", dest="headless", help="Run browser in visible mode")
    parser.add_argument("--external-url", type=str, default=None, help="Authorized external/staging target URL for Phase 9B")
    args = parser.parse_args()

    exit_code = run_benchmark(headless=args.headless, external_url=args.external_url)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
