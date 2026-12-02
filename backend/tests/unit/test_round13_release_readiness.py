"""
Round 13 Unit & Integration Tests — Release Readiness & Verification.

Covers all Round 13 requirements (Zero Gemini calls):
1. provider_verified is True ONLY if every call record's provider is Gemini;
   MockProvider run reports "provider: MOCK (not a real model), provider_verified: no".
2. test_data/evoberry_pediatric.json contains canonical fields and live CLI command loads the file.
3. Tests write evidence to a temp directory, never evidence/; test fails if evidence/ changes.
4. test_cli_main_entry_point_with_fake_providers passes with GEMINI_API_KEY unset.
5. README.md, .env.example, and make_release_zip.py exist and exclude .env, evidence/, node_modules, caches, and scratch files.
6. Multi-bubble bot replies (with question in the first bubble) are joined into one bot message.
7. When the oracle ends a run FAIL, a Defect is created with requirement link, quoted transcript turns, and screenshots.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock
import zipfile

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.harness.run_execution_context import RunExecutionContext
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentState,
    ChatTurn,
    OracleEvaluationResult,
    RequirementAuditItem,
    StopCondition,
)
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.domain.models.navigation import PageState, ScreenClassification
from backend.app.domain.models.provider_policy import ExecutionMode, ProviderCallRecord
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.tests.conftest import snapshot_evidence_dir


REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_I = FIXTURES_DIR / "fixture_i_multi_bubble_question_first.html"


def test_01_provider_verified_true_only_when_every_call_record_is_gemini():
    """Item 1a: provider_verified is True ONLY if every call record's provider is Gemini."""
    # Case A: All call records are Gemini -> True
    ctx_ok = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash")
    ctx_ok.record_call(ProviderCallRecord(provider="gemini", model="gemini-2.5-flash", success=True))
    ctx_ok.record_call(ProviderCallRecord(provider="GeminiAdapter", model="gemini-2.5-flash", success=True))
    prov_ok = ctx_ok.build_run_provenance()
    assert prov_ok.provider_verified is True

    # Case B: Empty call records -> False
    ctx_empty = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash")
    assert ctx_empty.build_run_provenance().provider_verified is False

    # Case C: Mixed Gemini + Ollama call records (even without switch_to_fallback called) -> False
    ctx_mixed = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash")
    ctx_mixed.record_call(ProviderCallRecord(provider="gemini", model="gemini-2.5-flash", success=True))
    ctx_mixed.record_call(ProviderCallRecord(provider="ollama", model="qwen2.5-coder:7b", success=True))
    assert ctx_mixed.build_run_provenance().provider_verified is False

    # Case D: Mixed Gemini + MockProvider call records -> False
    ctx_mock_mix = RunExecutionContext(configured_provider="gemini", configured_model="gemini-2.5-flash")
    ctx_mock_mix.record_call(ProviderCallRecord(provider="gemini", model="gemini-2.5-flash", success=True))
    ctx_mock_mix.record_call(ProviderCallRecord(provider="MockProvider", model="mock-agent", success=True))
    prov_mock_mix = ctx_mock_mix.build_run_provenance()
    assert prov_mock_mix.provider_verified is False
    assert prov_mock_mix.certification_note == "provider: MOCK (not a real model), provider_verified: no"


def test_02_mock_provider_run_reports_mock_and_provider_verified_no(tmp_path: Path, capsys):
    """Item 1b: A MockProvider run must report 'provider: MOCK (not a real model), provider_verified: no'."""
    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.capture_screenshot.return_value = b"fake_png"
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = PageState(
        url="http://127.0.0.1:8088/chat",
        title="Chat",
        visible_text_summary="Hello! How can I help?",
        interactive_elements=[],
    )

    provider = MockProvider(
        canned_actions=[
            {
                "action": "control_finish_pass",
                "verdict": "PASS",
                "reasoning": "Completed",
                "confidence": 0.99,
            }
        ]
    )
    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        evidence_dir=str(tmp_path / "ev_mock"),
    )
    scenario = QAScenario(
        id="scen-mock-verify",
        persona=Persona(id="p1", name="Test User", tone="polite"),
        goal="Greet bot",
        requirements_text=["Bot greets user"],
        max_actions=2,
    )
    result = agent.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")
    captured = capsys.readouterr().out

    expected_msg = "provider: MOCK (not a real model), provider_verified: no"
    assert result.provider_verified is False
    assert result.is_certified is False
    assert result.certification_note == expected_msg
    assert expected_msg in result.evidence_notes
    assert expected_msg in captured


def test_03_evoberry_pediatric_json_and_live_command_uses_file():
    """Item 2: Verify test_data/evoberry_pediatric.json content and README live command uses --test-data-file."""
    td_file = REPO_ROOT / "test_data" / "evoberry_pediatric.json"
    assert td_file.is_file()
    data = json.loads(td_file.read_text(encoding="utf-8"))
    expected = {
        "is_child_name": "yes",
        "child_name": "Ravi Kumar",
        "child_age": "7",
        "appointment_type": "General Pediatrics",
        "preferred_day": "Tuesday",
        "preferred_time": "2:00 PM",
        "guardian_name": "Rahul Sharma",
        "guardian_phone": "9000000000",
    }
    assert data == expected

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--test-data-file test_data/evoberry_pediatric.json" in readme_text


def test_04_evidence_directory_unchanged_during_suite(_evidence_dir_session_baseline):
    """Item 3: Fail if evidence/ changed during the suite; verify default agent redirects to temp dir."""
    current_snap = snapshot_evidence_dir(deep=True)
    assert current_snap == _evidence_dir_session_baseline, (
        "Repository evidence/ directory changed during the test suite!"
    )

    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_obs = MagicMock(spec=PageObserver)
    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        evidence_dir="evidence",
    )
    assert agent.evidence_dir.resolve() != (REPO_ROOT / "evidence").resolve()


def test_05_cli_main_entry_point_passes_with_gemini_api_key_unset(monkeypatch):
    """Item 4: test_cli_main_entry_point_with_fake_providers passes with GEMINI_API_KEY unset."""
    from backend.tests.unit.test_provider_policy_integration import (
        test_cli_main_entry_point_with_fake_providers,
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    test_cli_main_entry_point_with_fake_providers(monkeypatch)


def test_06_release_zip_excludes_forbidden_files_and_prints_size(tmp_path: Path, capsys):
    """Item 5: Verify README.md, .env.example, and make_release_zip.py exclusions and size output."""
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / ".env.example").is_file()
    assert (REPO_ROOT / "make_release_zip.py").is_file()

    from make_release_zip import build_release_zip

    out_zip = tmp_path / "test_release.zip"
    build_release_zip(root_dir=REPO_ROOT, output_path=out_zip)
    out_text = capsys.readouterr().out

    assert out_zip.is_file()
    assert out_zip.stat().st_size > 0
    assert "[RELEASE ZIP] Created" in out_text
    assert "bytes" in out_text

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        assert "README.md" in names
        assert ".env.example" in names
        assert ".env" not in names
        assert not any(n.startswith("evidence/") for n in names)
        assert not any(n.startswith("node_modules/") for n in names)
        assert not any("__pycache__" in n for n in names)
        assert not any(n.startswith(".pytest_cache/") for n in names)
        assert "build_157_detailed_matrix.py" not in names


def test_07_multi_bubble_bot_reply_with_question_in_first_bubble_joined():
    """Item 6: Join ALL bot bubbles that appear after the user's message into one bot message."""
    adapter = PlaywrightAdapter()
    adapter.start(headless=True)
    try:
        adapter.navigate(FIXTURE_I.as_uri())
        adapter.send_message("Ravi Kumar")
        cfg = StreamingResponseConfig(
            initial_response_timeout=5.0,
            stability_window=0.3,
            dom_quiet_window=0.1,
            poll_interval=0.05,
            max_total_timeout=8.0,
        )
        res = adapter.observe_response(config=cfg)
        assert res.is_complete and not res.timed_out
        assert len(res.messages) == 2
        assert "First, is Ravi Kumar the child's name or the parent's name?" in res.messages[0]
        assert "Please reply with 'yes' if it is the child's name" in res.messages[1]
        # Both bubbles are joined into res.text
        assert "First, is Ravi Kumar the child's name or the parent's name?" in res.text
        assert "Please reply with 'yes' if it is the child's name" in res.text
        assert "?" in res.text
    finally:
        adapter.stop()


def test_08_oracle_fail_creates_defect_with_requirement_link_quoted_turns_and_screenshots(tmp_path: Path):
    """Item 7: When the oracle ends a run FAIL, create a Defect with requirement link, quoted turns, and screenshots."""
    state = AgentState(
        execution_id="exec-oracle-fail-13",
        scenario_id="scen-oracle-fail",
        requirement_id="REQ-PED-01",
        goal="Book pediatric appointment after collecting required slots",
        requirements=[
            "Chatbot must collect child age before confirming appointment.",
        ],
        target_url="http://127.0.0.1:8088/chat",
        chatbot_reached=True,
        conversation_history=[
            ChatTurn(turn_id=1, actor="CHATBOT", message="Hello! What is the child's name?", timestamp="2026-11-18T00:00:01Z"),
            ChatTurn(turn_id=2, actor="USER", message="Ravi Kumar", timestamp="2026-11-18T00:00:02Z"),
            ChatTurn(turn_id=3, actor="CHATBOT", message="Your appointment for Ravi Kumar is confirmed!", timestamp="2026-11-18T00:00:03Z"),
        ],
    )

    shot_1 = str(tmp_path / "step_001.png")
    shot_2 = str(tmp_path / "step_002.png")

    oracle_eval = OracleEvaluationResult(
        verdict="FAIL",
        audits=[
            RequirementAuditItem(
                requirement_id="REQ-1",
                status="VIOLATED",
                reason="Chatbot confirmed appointment in turn 3 without collecting child age.",
                evidence_turn_ids=[2, 3],
            )
        ],
        reasoning="Requirement REQ-1 violated: premature confirmation without child age.",
        confidence=0.98,
    )

    fail_action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Requirement REQ-1 violated: premature confirmation without child age.",
        confidence=0.98,
        oracle_evaluation=oracle_eval,
    )
    rec = AgentActionRecord(
        step_id=2,
        timestamp="2026-11-18T00:00:04Z",
        page_url="http://127.0.0.1:8088/chat",
        page_title="Chat",
        screen_type="CHATBOT_ACTIVE",
        action=fail_action,
        provider="gemini",
        model="gemini-2.5-flash",
        is_mock=False,
        latency_ms=10.0,
        execution_success=True,
        screenshot_path=shot_2,
    )

    result = AutonomousQAAgent._make_result(
        exec_id="exec-oracle-fail-13",
        state=state,
        stop=StopCondition.FAIL,
        reason=fail_action.reasoning,
        action_records=[rec],
        total_llm_latency_ms=120.0,
        wall_start=100.0,
        evidence_dir=str(tmp_path),
        screenshot_paths=[shot_1],
        provider="gemini",
        model="gemini-2.5-flash",
        is_mock=False,
    )

    assert result.stop_condition == StopCondition.FAIL
    assert result.defect is not None
    assert len(result.defects) == 1

    defect = result.defect
    # 1. Requirement link
    assert defect.requirement_id == "REQ-1"
    assert "REQ-1: Chatbot must collect child age before confirming appointment." in defect.violated_rule
    assert "requirement:REQ-1" in defect.evidence_references

    # 2. Quoted transcript turns
    assert len(defect.conversation_transcript) == 3
    assert 'Turn 2 [USER]: "Ravi Kumar"' in defect.observed_behavior
    assert 'Turn 3 [CHATBOT]: "Your appointment for Ravi Kumar is confirmed!"' in defect.observed_behavior
    assert any('"Ravi Kumar"' in t.get("quoted", "") for t in defect.conversation_transcript)

    # 3. Screenshots
    assert shot_1 in defect.screenshots
    assert shot_2 in defect.screenshots
    assert defect.screenshot_path in (shot_1, shot_2)
