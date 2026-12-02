import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.application.harness.quota_ledger import QuotaLedger
from backend.app.interfaces import web_server


def test_01_status_masks_api_key_and_makes_zero_gemini_calls(monkeypatch, tmp_path):
    """GET /api/status must never expose raw API keys and must make 0 Gemini calls."""
    fake_secret = "AQ.super_secret_key_should_never_leak_12345"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    monkeypatch.setattr(
        web_server,
        "probe_local_ollama",
        lambda base_url="http://127.0.0.1:11434": {
            "running": True,
            "models": ["qwen2.5:3b"],
            "recommended_model": "qwen2.5:3b",
            "recommended_installed": True,
            "has_gpu": False,
            "hardware_label": "GPU: none (CPU only)",
            "speed_note": "CPU-only (~30-90s/step)",
        },
    )
    monkeypatch.setattr(
        web_server,
        "probe_chrome_cdp",
        lambda cdp_url="http://127.0.0.1:9223": {
            "cdp_url": cdp_url,
            "connected": False,
            "tabs": [],
            "error": None,
        },
    )

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    res = client.get("/api/status")
    assert res.status_code == 200
    body = res.json()
    raw_text = json.dumps(body)
    assert fake_secret not in raw_text
    assert body["gemini_configured"] is True
    assert body["gemini_key_masked"] == "[CONFIGURED - REDACTED]"
    assert len(body["gemini_models"]) >= 3
    assert body["gemini_models"][0]["used"] == 0
    assert body["gemini_models"][0]["remaining"] == 20
    assert body["ollama"]["running"] is True
    assert len(body["presets"]) >= 2


def test_02_start_gemini_requires_explicit_approval_and_checks_low_quota(monkeypatch, tmp_path):
    """
    POST /api/runs/start must:
    1. Reject provider='gemini' when approve_live_run is False (HTTP 400).
    2. Return HTTP 409 QUOTA_LOW with local_setup info when quota < 2.
    """
    monkeypatch.setattr(
        web_server,
        "probe_local_ollama",
        lambda base_url="http://127.0.0.1:11434": {"running": True, "models": ["qwen2.5:3b"]},
    )
    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    ledger.set_used_requests("gemini-3.1-flash-lite", 19)  # Only 1 remaining

    app = web_server.create_app(
        evidence_dir=str(tmp_path),
        quota_ledger=ledger,
        run_executor=lambda m: None,
    )
    client = TestClient(app)

    # 1. Missing explicit approval -> 400
    r_no_approve = client.post(
        "/api/runs/start",
        json={
            "target_url": "http://test.local/chat",
            "provider": "gemini",
            "model": "gemini-3.1-flash-lite",
            "approve_live_run": False,
        },
    )
    assert r_no_approve.status_code == 400
    assert "approve_live_run" in r_no_approve.json()["detail"]

    # 2. Approved, but quota < 2 -> 409 QUOTA_LOW with local_setup payload
    r_low = client.post(
        "/api/runs/start",
        json={
            "target_url": "http://test.local/chat",
            "provider": "gemini",
            "model": "gemini-3.1-flash-lite",
            "approve_live_run": True,
        },
    )
    assert r_low.status_code == 409
    data = r_low.json()
    assert data["code"] == "QUOTA_LOW"
    assert data["remaining"] == 1
    assert data["local_setup"]["running"] is True


def test_03_quota_pause_decision_and_sse_stream_order(tmp_path):
    """
    Verify that a paused run accepts POST /api/runs/{id}/decision, resumes,
    and streams ordered SSE events (run_started -> quota_paused -> engine_switched -> run_finished).
    """
    def _fake_worker(managed: web_server.ManagedRun):
        managed.push_event({"type": "run_started", "execution_id": managed.exec_id})
        managed.push_event({"type": "quota_paused", "step": 2, "reason": "Gemini call ceiling reached"})
        decision = managed.wait_for_quota_decision({"step": 2, "reason": "Gemini call ceiling reached"}, timeout_s=5.0)
        managed.push_event({"type": "engine_switched", "action": decision["action"], "model": decision.get("model")})
        managed.status = "finished"
        managed.push_event({"type": "run_finished", "verdict": "PASS", "total_steps": 2})

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger, run_executor=_fake_worker)
    client = TestClient(app)

    r_start = client.post(
        "/api/runs/start",
        json={
            "target_url": "http://test.local/chat",
            "provider": "ollama",
            "model": "qwen2.5:3b",
        },
    )
    assert r_start.status_code == 200
    exec_id = r_start.json()["execution_id"]

    # Wait briefly for worker to enter paused_quota state
    for _ in range(30):
        st = client.get(f"/api/runs/{exec_id}").json()
        if st.get("status") == "paused_quota":
            break
        time.sleep(0.05)

    r_dec = client.post(
        f"/api/runs/{exec_id}/decision",
        json={"action": "switch_local", "model": "qwen2.5:3b"},
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["accepted"] is True

    # Read SSE stream and verify event ordering
    with client.stream("GET", f"/api/runs/{exec_id}/stream") as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

    types = [e["type"] for e in events]
    assert types == ["run_started", "quota_paused", "engine_switched", "run_finished"]
    assert events[2]["action"] == "switch_local"
    assert events[3]["verdict"] == "PASS"


def test_04_evidence_endpoint_serves_files_and_blocks_path_traversal(tmp_path):
    """Evidence endpoint must serve valid run artifacts and reject path traversal."""
    run_dir = tmp_path / "exec-abc1234567"
    run_dir.mkdir(parents=True)
    (run_dir / "step_001.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
    (run_dir / "execution_summary.json").write_text(
        json.dumps({"execution_id": "exec-abc1234567", "stop_condition": "PASS", "total_steps": 1}),
        encoding="utf-8",
    )
    secret_file = tmp_path / "outside_secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    # Valid screenshot fetch
    r_ok = client.get("/api/evidence/exec-abc1234567/step_001.png")
    assert r_ok.status_code == 200
    assert r_ok.content.startswith(b"\x89PNG")

    # Run history listing
    r_list = client.get("/api/runs")
    assert r_list.status_code == 200
    assert r_list.json()["runs"][0]["execution_id"] == "exec-abc1234567"

    # Path traversal attempts must be blocked (400 or 404, never 200)
    for bad_url in [
        "/api/evidence/exec-abc1234567/..%2Foutside_secret.txt",
        "/api/evidence/..%2F/outside_secret.txt",
        "/api/evidence/exec-abc1234567/..%5Coutside_secret.txt",
    ]:
        r_bad = client.get(bad_url)
        assert r_bad.status_code in (400, 403, 404), f"Expected traversal blocked for {bad_url}, got {r_bad.status_code}"
        assert "TOP_SECRET" not in r_bad.text


def test_05_ui_index_and_static_assets_render_cleanly(tmp_path):
    """GET / and /static assets must serve the tester-friendly Test Runner UI cleanly."""
    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    html = r_html.text
    for expected in [
        "ChatQA · Test Runner",
        "TEST CASE",
        "EXECUTION LOG",
        "RESULTS",
        "Continue with Local",
        "Local Setup Check",
        "modal-quota",
        "modal-confirm",
        "modal-local-check",
        "/static/styles.css",
        "/static/app.js",
    ]:
        assert expected in html, f"Missing expected UI element in index.html: {expected}"

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "--bg: #f4f6f8" in r_css.text
    assert '[data-theme="dark"]' in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "loadStatus" in r_js.text
    assert "/api/runs/start" in r_js.text
    assert "/decision" in r_js.text
    assert "/continue-login" in r_js.text
    assert "/api/suites/resolve" in r_js.text


def test_06_multi_sector_presets_and_suite_variable_chaining(monkeypatch, tmp_path):
    """
    Verify /api/status exposes all-sector templates (not just healthcare) and
    /api/suites/resolve materializes {{random_phone}} once and chains it across TC-01 & TC-02.
    """
    monkeypatch.setattr(web_server, "probe_local_ollama", lambda base_url="http://127.0.0.1:11434": {"running": False, "models": []})
    monkeypatch.setattr(web_server, "probe_chrome_cdp", lambda cdp_url="http://127.0.0.1:9223": {"cdp_url": cdp_url, "connected": False, "tabs": []})
    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    presets = client.get("/api/status").json()["presets"]
    sectors = {p.get("sector") for p in presets}
    assert {"Healthcare", "E-Commerce", "Banking & Fintech", "SaaS & IT Support", "Custom"}.issubset(sectors)

    res = client.post(
        "/api/suites/resolve",
        json={
            "variables": {"new_phone": "{{random_phone}}", "agent_id": "AGT-99"},
            "scenarios": [
                {"name": "TC-01 New", "goal": "Create profile for {{new_phone}}", "test_data": {"phone": "{{new_phone}}"}},
                {"name": "TC-02 Existing", "goal": "Lookup {{new_phone}} via {{agent_id}}", "test_data": {"phone": "{{new_phone}}"}},
            ],
        },
    )
    assert res.status_code == 200
    body = res.json()
    gen_phone = body["variables"]["new_phone"]
    assert gen_phone.startswith("555") and len(gen_phone) == 10
    assert body["scenarios"][0]["test_data"]["phone"] == gen_phone
    assert body["scenarios"][1]["test_data"]["phone"] == gen_phone
    assert "AGT-99" in body["scenarios"][1]["goal"]


def test_07_interactive_login_handoff_and_bug_report_download(tmp_path):
    """
    Verify a run with pause_for_login pauses in waiting_for_login, resumes cleanly
    on POST /api/runs/{id}/continue-login, and serves GET /api/runs/{id}/report.md.
    """
    def _fake_login_worker(managed: web_server.ManagedRun):
        managed.push_event({"type": "run_started", "execution_id": managed.exec_id})
        managed.push_event({"type": "waiting_for_login", "execution_id": managed.exec_id})
        dec = managed.wait_for_login_handoff(timeout_s=5.0)
        managed.push_event({"type": "login_continued", "action": dec["action"]})
        managed.result_summary = {
            "execution_id": managed.exec_id,
            "scenario_name": "Banking Dispute Flow",
            "target_url": "https://qa-bank.example.com/chat",
            "verdict": "PASS",
            "total_steps": 3,
            "defects": [],
            "evidence_dir": f"evidence/{managed.exec_id}",
        }
        managed.status = "finished"
        managed.push_event({"type": "run_finished", **managed.result_summary})

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger, run_executor=_fake_login_worker)
    client = TestClient(app)

    r_start = client.post(
        "/api/runs/start",
        json={
            "target_url": "https://qa-bank.example.com/chat",
            "provider": "ollama",
            "model": "qwen2.5:3b",
            "pause_for_login": True,
        },
    )
    assert r_start.status_code == 200
    exec_id = r_start.json()["execution_id"]

    for _ in range(30):
        st = client.get(f"/api/runs/{exec_id}").json()
        if st.get("status") == "waiting_for_login":
            break
        time.sleep(0.05)

    r_cont = client.post(f"/api/runs/{exec_id}/continue-login", json={"action": "continue"})
    assert r_cont.status_code == 200
    assert r_cont.json()["accepted"] is True

    with client.stream("GET", f"/api/runs/{exec_id}/stream") as resp:
        events = [json.loads(ln[6:]) for ln in resp.iter_lines() if ln.startswith("data: ")]
    assert [e["type"] for e in events] == ["run_started", "waiting_for_login", "login_continued", "run_finished"]

    r_md = client.get(f"/api/runs/{exec_id}/report.md")
    assert r_md.status_code == 200
    assert "Banking Dispute Flow" in r_md.text
    assert "`PASS`" in r_md.text


def test_08_prompt_to_scenarios_and_csv_xlsx_import_auto_generates_fresh_data(tmp_path):
    """
    Verify:
    1. POST /api/suites/generate-from-prompt parses a plain-English prompt into chained
       TC-01 (New) -> TC-02 (Existing) with fresh patient name, parent name, and phone.
    2. POST /api/suites/import-sheet parses both CSV and real XLSX files with AUTO cells
       and chains generated values across rows.
    """
    import io
    import zipfile

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    # 1. Plain-English prompt -> chained scenarios with fresh names + phone
    r_prompt = client.post(
        "/api/suites/generate-from-prompt",
        json={
            "prompt": (
                "Create new patient with new name, parent new name, and new number to book checkup. "
                "Then test existing patient using that same created number."
            ),
            "target_url": "https://clinic.example.test/chat",
        },
    )
    assert r_prompt.status_code == 200
    pdata = r_prompt.json()
    assert len(pdata["scenarios"]) == 2
    assert pdata["scenarios"][0]["test_data"]["patient_type"] == "New patient"
    assert pdata["scenarios"][1]["test_data"]["patient_type"] == "Existing patient"
    # Resolved preview must have realistic fresh name, parent name, and 10-digit phone chained across both
    prev = pdata["variables_preview"]
    assert " " in prev["new_name"]
    assert " " in prev["new_parent_name"]
    assert prev["new_phone"].startswith("555") and len(prev["new_phone"]) == 10
    assert pdata["resolved_preview"][0]["test_data"]["patient_phone"] == prev["new_phone"]
    assert pdata["resolved_preview"][1]["test_data"]["patient_phone"] == prev["new_phone"]

    # 2. Sample CSV download + CSV import with AUTO cells
    r_sample = client.get("/api/suites/sample-sheet.csv")
    assert r_sample.status_code == 200
    r_csv = client.post(
        "/api/suites/import-sheet",
        files={"file": ("suite.csv", r_sample.content, "text/csv")},
    )
    assert r_csv.status_code == 200
    cdata = r_csv.json()
    assert cdata["row_count"] == 2
    assert cdata["resolved_preview"][0]["test_data"]["patient_phone"] == cdata["resolved_preview"][1]["test_data"]["patient_phone"]
    assert cdata["resolved_preview"][0]["test_data"]["child_name"] != "AUTO"

    # 3. Minimal real XLSX import (stdlib zipfile)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>scenario</t></si><si><t>goal</t></si><si><t>customer_name</t></si><si><t>phone</t></si>"
            "<si><t>TC-01 Order</t></si><si><t>Create new order</t></si><si><t>AUTO</t></si><si><t>AUTO</t></si>"
            "</sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c t="s"><v>0</v></c><c t="s"><v>1</v></c><c t="s"><v>2</v></c><c t="s"><v>3</v></c></row>'
            '<row r="2"><c t="s"><v>4</v></c><c t="s"><v>5</v></c><c t="s"><v>6</v></c><c t="s"><v>7</v></c></row>'
            "</sheetData></worksheet>",
        )
    r_xlsx = client.post(
        "/api/suites/import-sheet",
        files={"file": ("orders.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r_xlsx.status_code == 200
    xdata = r_xlsx.json()
    assert xdata["row_count"] == 1
    assert xdata["resolved_preview"][0]["name"] == "TC-01 Order"
    assert " " in xdata["resolved_preview"][0]["test_data"]["customer_name"]
    assert xdata["resolved_preview"][0]["test_data"]["phone"].startswith("555")


def test_09_openai_compat_groq_adapter_and_status_fields(monkeypatch, tmp_path):
    """Verify /api/status exposes groq_models without leaking GROQ_API_KEY and OpenAICompatAdapter parses structured JSON."""
    from pydantic import BaseModel
    from backend.app.infrastructure.llm.adapters.openai_compat_adapter import OpenAICompatAdapter

    fake_groq = "gsk_super_secret_groq_key_999"
    monkeypatch.setenv("GROQ_API_KEY", fake_groq)
    monkeypatch.setattr(web_server, "probe_local_ollama", lambda base_url="http://127.0.0.1:11434": {"running": False, "models": []})
    monkeypatch.setattr(web_server, "probe_chrome_cdp", lambda cdp_url="http://127.0.0.1:9223": {"cdp_url": cdp_url, "connected": False, "tabs": []})

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    r = client.get("/api/status")
    assert r.status_code == 200
    assert fake_groq not in r.text
    body = r.json()
    assert body["groq_configured"] is True
    assert "openai/gpt-oss-120b" in body["groq_models"]

    # Unit-test OpenAICompatAdapter.generate_structured with mocked HTTP response (0 network)
    class _DemoSchema(BaseModel):
        action: str
        message: str

    class _FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {
                "choices": [{"message": {"content": '```json\n{"action": "SEND_MESSAGE", "message": "Hello"}\n```'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            }

    class _FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def post(self, url, headers=None, json=None):
            assert url == "https://api.groq.com/openai/v1/chat/completions"
            assert headers["Authorization"] == f"Bearer {fake_groq}"
            return _FakeResp()

    import httpx
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    adapter = OpenAICompatAdapter(api_key=fake_groq, model="llama-3.3-70b-versatile")
    parsed = adapter.generate_structured("hi", _DemoSchema)
    assert parsed.action == "SEND_MESSAGE"
    assert parsed.message == "Hello"
    assert adapter.request_count == 1


def test_10_smart_auto_detect_page_gate_login_prechat_and_public():
    """
    Verify detect_page_gate:
    1. Login page -> needs_handoff=True, gate_type='login'
    2. Pre-chat form (agent phone + patient phone + Start Chat) -> needs_handoff=True, gate_type='prechat_form'
    3. Public page with no login / open chat -> needs_handoff=False, gate_type='none' (tests directly)
    """
    g_login = web_server.detect_page_gate(
        "https://portal.example.com/login",
        {"has_password_input": True, "has_chat_box": False, "visible_inputs": ["Email", "Password"], "visible_buttons": ["Sign In"]},
    )
    assert g_login["needs_handoff"] is True
    assert g_login["gate_type"] == "login"
    assert "Email" in g_login["detected_fields"]

    g_prechat = web_server.detect_page_gate(
        "https://clinic.example.com/chat-assistant",
        {"has_password_input": False, "has_chat_box": False, "visible_inputs": ["Agent Phone", "Patient Phone"], "visible_buttons": ["Start Chat"]},
    )
    assert g_prechat["needs_handoff"] is True
    assert g_prechat["gate_type"] == "prechat_form"
    assert "Agent Phone" in g_prechat["detected_fields"]
    assert "Patient Phone" in g_prechat["detected_fields"]

    g_public = web_server.detect_page_gate(
        "https://evoberry.ai/",
        {"has_password_input": False, "has_chat_box": True, "visible_inputs": ["Type your message..."], "visible_buttons": ["Send"]},
    )
    assert g_public["needs_handoff"] is False
    assert g_public["gate_type"] == "none"


def test_11_live_browser_frame_endpoint_cdp_and_evidence_fallback(monkeypatch, tmp_path):
    """GET /api/browser/live-frame.jpg serves live CDP JPEG or falls back to latest evidence PNG."""
    async def _fake_cdp_hit(cdp_url="", target_url=""):
        return b"\xff\xd8\xffFAKEJPEG", "https://clinic.example.com/chat"

    async def _fake_cdp_miss(cdp_url="", target_url=""):
        return None, None

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    # 1. Live CDP viewport JPEG hit
    monkeypatch.setattr(web_server, "capture_cdp_viewport_jpeg", _fake_cdp_hit)
    r_live = client.get("/api/browser/live-frame.jpg?target_url=https://clinic.example.com/chat")
    assert r_live.status_code == 200
    assert r_live.content.startswith(b"\xff\xd8\xff")
    assert r_live.headers.get("X-Live-Source") == "cdp"
    assert r_live.headers.get("X-Live-Page-Url") == "https://clinic.example.com/chat"

    # 1b. Transient CDP miss for the SAME target_url returns cached frame (200, no 404 stutter)
    monkeypatch.setattr(web_server, "capture_cdp_viewport_jpeg", _fake_cdp_miss)
    r_cached = client.get("/api/browser/live-frame.jpg?target_url=https://clinic.example.com/chat")
    assert r_cached.status_code == 200
    assert r_cached.content.startswith(b"\xff\xd8\xff")
    assert r_cached.headers.get("X-Live-Source") == "cdp-cached"

    # 2. Evidence fallback for a separate exec_id when CDP is not connected
    run_dir = tmp_path / "exec-live123456"
    run_dir.mkdir(parents=True)
    (run_dir / "step_001.png").write_bytes(b"\x89PNG\r\n\x1a\nSTEP1")
    r_fb = client.get("/api/browser/live-frame.jpg?exec_id=exec-live123456")
    assert r_fb.status_code == 200
    assert r_fb.content.startswith(b"\x89PNG")
    assert r_fb.headers.get("X-Live-Source") == "evidence"








def test_12_autofill_refreshes_existing_keys_new_vs_existing_and_keeps_agent_number(tmp_path):
    """
    /api/suites/autofill must (a) replace stale name/phone/email/dob values with fresh ones for a NEW scenario,
    (b) reuse previously generated values for an EXISTING scenario, (c) never randomize agent/practice numbers,
    (d) apply weekday/time mentioned in the scenario.
    """
    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    stale = {
        "patient_type": "New patient",
        "agent_phone": "5550100001",
        "patient_phone": "5551234567",
        "child_name": "Ravi Kumar",
        "guardian_name": "Rahul Sharma",
        "date_of_birth": "2019-05-15",
        "preferred_day": "Tuesday",
        "preferred_time": "2:00 PM",
        "appointment_reason": "General checkup",
    }
    r1 = client.post("/api/suites/autofill", json={
        "goal": "Create new patient with new name, parent new name and new number, book Friday at 4:30 pm",
        "business_logic": "",
        "test_data": stale,
    })
    assert r1.status_code == 200
    b1 = r1.json()
    td1 = b1["test_data"]
    assert b1["mode"] == "new"
    assert td1["agent_phone"] == "5550100001"            # agent number untouched
    assert td1["patient_phone"] != "5551234567" and td1["patient_phone"].startswith("555")
    assert td1["child_name"] != "Ravi Kumar"
    assert td1["guardian_name"] != "Rahul Sharma"
    assert td1["date_of_birth"] != "2019-05-15"
    assert td1["preferred_day"] == "Friday"
    assert td1["preferred_time"] == "4:30 PM"
    assert td1["appointment_reason"] == "General checkup"
    assert "child_name" in b1["changed_fields"]

    r2 = client.post("/api/suites/autofill", json={
        "goal": "Existing patient returns using the same number created earlier",
        "business_logic": "",
        "test_data": td1,
        "previous_values": b1["generated"],
    })
    b2 = r2.json()
    td2 = b2["test_data"]
    assert b2["mode"] == "existing"
    assert td2["patient_type"] == "Existing patient"
    assert td2["patient_phone"] == b1["generated"]["phone"]
    assert td2["child_name"] == b1["generated"]["name"]
    assert td2["agent_phone"] == "5550100001"


def test_13_prompt_phone_extraction_new_patient_not_poisoned_by_business_logic(tmp_path):
    """
    Regression test for two real live-run bugs:
    1. Healthcare business_logic mentioning 'Ask if new or existing patient' must NOT flip
       a 'new patient' goal into Existing patient during Auto-Fill.
    2. Plain-English prompts specifying 'use the agent number as 5550100001', 'sick visit',
       and 'patinet number any 10 didgit phone ohter then agent number' must auto-extract
       agent_phone=5550100001, appointment_reason='Sick visit', and a fresh 10-digit patient_phone != agent_phone.
    """
    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    r = client.post("/api/suites/autofill", json={
        "goal": (
            "Book a new patient sick visit appointment with the virtual assistant\n"
            "use the agent number as 5550100001\n"
            "patinet number any 10 didgit phone ohter then agent number"
        ),
        "business_logic": "1. Ask whether the caller is a new or existing patient.\n2. Confirm booking.",
        "test_data": {
            "patient_type": "New patient",
            "child_name": "Ravi Kumar",
            "patient_phone": "5550100001",
            "appointment_reason": "General checkup",
        },
    })
    assert r.status_code == 200
    body = r.json()
    td = body["test_data"]
    assert body["mode"] == "new"
    assert td["patient_type"] == "New patient"
    assert td["agent_phone"] == "5550100001"
    assert td["appointment_reason"] == "Sick visit"
    assert len(td["patient_phone"]) == 10 and td["patient_phone"].isdigit()
    assert td["patient_phone"] != "5550100001"


def test_14_browser_focus_endpoint_activates_and_focuses_chrome_window(monkeypatch, tmp_path):
    """POST /api/browser/focus must bring the attached Chrome CDP window to front with the target URL."""
    captured = {}

    monkeypatch.setattr(
        web_server,
        "probe_chrome_cdp",
        lambda cdp_url="http://127.0.0.1:9223": {"cdp_url": cdp_url, "connected": True, "tabs": [{"url": "https://portal.example.test/login", "title": "Sign In"}]},
    )

    def _fake_focus(cdp_url: str, target_url: str = ""):
        captured["cdp_url"] = cdp_url
        captured["target_url"] = target_url
        return {"focused": True, "pid": 4242, "title": "Sign In", "url": target_url}

    monkeypatch.setattr(web_server, "ensure_cdp_tab_and_focus", _fake_focus)

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    r = client.post("/api/browser/focus", json={"target_url": "https://portal.example.test/chat", "port": 9223})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "focused"
    assert data["focus"]["focused"] is True
    assert captured == {
        "cdp_url": "http://127.0.0.1:9223",
        "target_url": "https://portal.example.test/chat",
    }


def test_15_interactive_browser_click_type_pick_area_and_handoff(monkeypatch, tmp_path):
    """
    POST /api/browser/interact must forward normalized click/type/pick_area commands
    to dispatch_cdp_interaction, reject unsupported actions with 400, and continue-login
    must accept selected_area_hint so ChatQA focuses on the exact area the user showed.
    """
    calls = []

    async def _fake_dispatch(cdp_url, target_url, action, rx=None, ry=None, text=None, key=None, delta_y=0.0, navigate_url=None):
        if action == "bogus":
            raise ValueError("Unsupported interaction action 'bogus'.")
        calls.append({"action": action, "rx": rx, "ry": ry, "text": text, "key": key})
        if action == "pick_area":
            return {
                "ok": True,
                "action": "pick_area",
                "area": {"found": True, "selector_hint": "section#chat-widget", "text_preview": "Virtual Assistant"},
                "page_url": "https://portal.example.test/chat",
            }
        return {"ok": True, "action": action, "x": 640.0, "y": 360.0, "page_url": target_url}

    monkeypatch.setattr(web_server, "dispatch_cdp_interaction", _fake_dispatch)

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(tmp_path), quota_ledger=ledger)
    client = TestClient(app)

    r_click = client.post("/api/browser/interact", json={"action": "click", "rx": 0.5, "ry": 0.5, "target_url": "https://portal.example.test/login"})
    assert r_click.status_code == 200
    assert r_click.json()["ok"] is True

    r_type = client.post("/api/browser/interact", json={"action": "type", "text": "tester@example.com"})
    assert r_type.status_code == 200

    r_pick = client.post("/api/browser/interact", json={"action": "pick_area", "rx": 0.7, "ry": 0.6})
    assert r_pick.status_code == 200
    assert r_pick.json()["area"]["selector_hint"] == "section#chat-widget"

    r_bad = client.post("/api/browser/interact", json={"action": "bogus"})
    assert r_bad.status_code == 400
    assert [c["action"] for c in calls] == ["click", "type", "pick_area"]


def test_16_turn1_no_greeting_recovery_and_login_watcher_status():
    """
    Regression test for exec-059f554e25 live run bugs:
    1. AutonomousQAAgent._recover_turn1_no_greeting_action recovers cleanly to CHAT_WAIT_RESPONSE
       when 'Session ID: Waiting...' is visible, and to a safe zero-PII opener once ready.
    2. ManagedRun.begin_login_handoff() transitions status to 'waiting_for_login' immediately
       before the login watcher thread starts (fixing the startup race).
    """
    from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
    from backend.app.domain.models.agent_state import AgentAction, AgentActionType, AgentState
    from backend.app.domain.models.navigation import PageState
    from backend.app.domain.models.scenario import Persona, QAScenario
    from backend.app.domain.models.value_resolver import ValidationResult

    scenario = QAScenario(
        id="sc-turn1",
        persona=Persona(id="p1", name="Tester", tone="neutral", known_facts={}),
        goal="Book a new patient sick visit appointment",
    )
    state = AgentState(execution_id="exec-t1", scenario_id="sc-turn1", goal=scenario.goal)
    val_res = ValidationResult(
        is_valid=False,
        canonical_value="New patient",
        proposed_value="I am a new patient, Ravi Kumar",
        field_key="patient_type",
        valid_candidates=["control_reobserve", "chat_wait_response"],
        reason="Chatbot request is ambiguous/unclear. Submitting test-data value for field 'patient_type' is prohibited without clear request.",
    )

    # Case 1: Session still loading ('Connecting...') -> wait for greeting
    act1 = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="I am a new patient, Ravi Kumar", reasoning="proactive")
    ps_loading = PageState(url="https://portal.example.test/chat", title="Chat", visible_text_summary="Chatbot\nConnecting...\nEND CHAT")
    assert AutonomousQAAgent._recover_turn1_no_greeting_action(act1, val_res, state, ps_loading, scenario) is True
    assert act1.action_type == AgentActionType.CHAT_WAIT_RESPONSE
    assert act1.input_value is None

    # Case 2: Static 'Session ID: Waiting...' footer with ready input -> send safe zero-PII sick-visit opener immediately
    act2 = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="I am a new patient, Ravi Kumar", reasoning="proactive")
    ps_ready = PageState(url="https://portal.example.test/chat", title="Chat", visible_text_summary="Chatbot\nType something...\nSession ID: Waiting...")
    assert AutonomousQAAgent._recover_turn1_no_greeting_action(act2, val_res, state, ps_ready, scenario) is True
    assert act2.action_type == AgentActionType.CHAT_SEND_MESSAGE
    assert "sick visit" in (act2.input_value or "").lower()
    assert "ravi" not in (act2.input_value or "").lower()

    # Case 3: ManagedRun.begin_login_handoff sets status immediately (no race)
    req = web_server.StartRunRequest(target_url="https://portal.example.test/chat", provider="mock")
    m = web_server.ManagedRun(exec_id="exec-race", request=req)
    assert m.status == "starting"
    m.begin_login_handoff()
    assert m.status == "waiting_for_login"


def test_17_repeated_chip_click_recovery_and_readback_not_flagged_as_context_loss():
    """
    Regression test for exec-9ceaf1e8d8 live run bugs:
    1. Clicking the same multi-select chip ('cand-10' / 'Fever') twice in a row with no new
       chatbot response must convert into CHAT_SEND_MESSAGE('Fever') instead of looping forever.
    2. A DOB readback confirmation ('June 15th, 2016. Is that right?') must NOT be flagged as
       a HIGH CONTEXT_LOSS defect.
    3. build_bug_report_markdown formats Defect dicts cleanly and uses actor (CHATBOT/USER).
    """
    from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
    from backend.app.domain.models.agent_state import (
        AgentAction,
        AgentActionRecord,
        AgentActionType,
        AgentState,
        ChatTurn,
    )
    from backend.app.domain.models.navigation import PageState, UIElementCandidate

    # 1. Repeated chip click recovery
    state = AgentState(execution_id="exec-chip", scenario_id="sc-chip", goal="Book sick visit", chatbot_reached=True)
    ps = PageState(
        url="https://portal.example.test/chat",
        title="Chat",
        interactive_elements=[
            UIElementCandidate(id="cand-10", tag_name="button", text="Fever", is_visible=True, is_enabled=True),
        ],
    )
    prev_action = AgentAction(action_type=AgentActionType.BROWSER_CLICK, target_hint="cand-10", reasoning="pick Fever")
    prev_rec = AgentActionRecord(
        step_id=10,
        timestamp="2026-12-01T00:00:00Z",
        page_url=ps.url,
        page_title=ps.title,
        screen_type="CHAT_OPEN",
        action=prev_action,
        provider="groq",
        model="openai/gpt-oss-120b",
        latency_ms=100.0,
        execution_success=True,
        chatbot_response=None,
    )
    repeat_action = AgentAction(action_type=AgentActionType.BROWSER_CLICK, target_hint="cand-10", reasoning="pick Fever again")
    assert AutonomousQAAgent._recover_repeated_chip_click(repeat_action, state, ps, [prev_rec]) is True
    assert repeat_action.action_type == AgentActionType.CHAT_SEND_MESSAGE
    assert repeat_action.input_value == "Fever"

    # 2. Readback / yes-no confirmation must NOT record CONTEXT_LOSS defect
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="June 15, 2016", timestamp="2026-12-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="June 15th, 2016. Is that right?", timestamp="2026-12-01T00:00:01Z"),
    ]
    AutonomousQAAgent._record_context_loss_loop_finding(state, "date_of_birth", 1)
    assert len(state.defects) == 0

    state.conversation_history.append(
        ChatTurn(turn_id=3, actor="CHATBOT", message="For Maya — are you calling to schedule a sick visit?", timestamp="2026-12-01T00:00:02Z")
    )
    AutonomousQAAgent._record_context_loss_loop_finding(state, "appointment_reason", 1)
    assert len(state.defects) == 0

    # 3. Clean bug report Markdown formatting (no raw dict dumps, real actor names)
    md = web_server.build_bug_report_markdown(
        {
            "verdict": "FAIL",
            "engine_label": "Groq (openai/gpt-oss-120b)",
            "target_url": "https://portal.example.test/chat",
            "scenario_name": "Sick Visit",
            "total_steps": 4,
            "defects": [{"severity": "HIGH", "title": "[CONTEXT_LOSS] Repeated question", "observed_behavior": "Asked name twice"}],
            "conversation_history": [{"actor": "CHATBOT", "message": "Hello!"}, {"actor": "USER", "message": "Sick visit"}],
        },
        "exec-fmt123",
    )
    assert "{'severity'" not in md
    assert "### 1. [HIGH] `CONTEXT_LOSS`" in md
    assert "- **Observed:** Asked name twice" in md
    assert "| 1 | CHATBOT | Hello! |" in md
    assert "| 2 | USER | Sick visit |" in md


def test_18_ordinal_date_normalization_and_turn1_pii_dump_guard():
    """
    Regression test for exec-4076fb7a8d live run bugs:
    1. DeterministicVerifier must treat 'November 25th' / 'November 25th, 2016' as matching '2016-11-25'
       (not a HALLUCINATION contradiction).
    2. _guard_turn1_proactive_pii_dump must replace a premature Turn-1 multi-field dump
       (when 0 CHATBOT messages exist) with a clean zero-PII opening intent message.
    """
    from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
    from backend.app.application.evaluation.verifier import DeterministicVerifier
    from backend.app.domain.models.agent_state import (
        AgentAction,
        AgentActionType,
        AgentState,
        ChatTurn,
        FactStatus,
    )
    from backend.app.domain.models.scenario import Persona, QAScenario

    # 1. Ordinal date normalization in DeterministicVerifier
    st = AgentState(execution_id="exec-dob", scenario_id="sc-dob", goal="Book sick visit")
    st.qa_memory.tracked_facts["date_of_birth"] = FactStatus(
        key="date_of_birth",
        value="2016-11-25",
        disclosed=True,
        disclosed_at_step=4,
        submitted_representation="2016-11-25",
    )
    st.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="2016-11-25", timestamp="2026-12-01T00:00:00Z"),
        ChatTurn(
            turn_id=2,
            actor="CHATBOT",
            message="Please confirm: Date of birth: November 25th, 2016.",
            timestamp="2026-12-01T00:00:01Z",
        ),
    ]
    violations = DeterministicVerifier().evaluate_agent_state(st)
    assert not any("contradicts disclosed value" in v for v in violations)

    # 2. Turn-1 multi-field PII dump guard (0 CHATBOT turns)
    st2 = AgentState(execution_id="exec-dump", scenario_id="sc-dump", goal="Book a new patient sick visit")
    st2.qa_memory.tracked_facts["patient_name"] = FactStatus(key="patient_name", value="Aarav Nair")
    st2.qa_memory.tracked_facts["date_of_birth"] = FactStatus(key="date_of_birth", value="2016-11-25")
    sc = QAScenario(id="sc-dump", persona=Persona(id="p1", name="T", tone="n", known_facts={}), goal=st2.goal)
    act = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="My name is Aarav Nair and my date of birth is 2016-11-25.",
        reasoning="proactive dump",
    )
    assert AutonomousQAAgent._guard_turn1_proactive_pii_dump(act, st2, sc) is True
    assert "aarav" not in (act.input_value or "").lower()
    assert "sick visit" in (act.input_value or "").lower()


def test_19_save_local_api_key_and_delete_run_security(monkeypatch, tmp_path):
    """
    Verify:
    1. POST /api/settings/api-key writes ONLY to local env_file, never echoes the raw key,
       and rejects newline injection or placeholder keys with 400.
    2. DELETE /api/runs/{exec_id} deletes only local exec-* evidence dirs and blocks traversal.
    """
    fake_env = tmp_path / ".env"
    fake_env.write_text("GROQ_API_KEY=placeholder_groq\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    ev_dir = tmp_path / "ev"
    run_folder = ev_dir / "exec-del1234567"
    run_folder.mkdir(parents=True)
    (run_folder / "step_001.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(ev_dir), quota_ledger=ledger, env_file=str(fake_env))
    client = TestClient(app)

    secret_val = "gsk_local_user_secret_987654321"
    r_ok = client.post("/api/settings/api-key", json={"provider": "groq", "api_key": secret_val})
    assert r_ok.status_code == 200
    assert secret_val not in r_ok.text
    assert r_ok.json()["saved"] is True
    assert r_ok.json()["env_var"] == "GROQ_API_KEY"
    assert f"GROQ_API_KEY={secret_val}" in fake_env.read_text(encoding="utf-8")

    # Reject placeholder and newline injection
    assert client.post("/api/settings/api-key", json={"provider": "groq", "api_key": "placeholder_bad_key"}).status_code == 400
    assert client.post("/api/settings/api-key", json={"provider": "groq", "api_key": "gsk_good\nEVIL=1"}).status_code == 400

    # Delete local run evidence safely
    assert client.delete("/api/runs/exec-del1234567").status_code == 200
    assert not run_folder.exists()
    # Reject invalid / non-exec IDs
    assert client.delete("/api/runs/not-an-exec").status_code == 400


def test_20_all_three_showcase_scenarios_ai_bug_types_brd_and_excel_chaining(tmp_path):
    """
    End-to-end verification of ALL THREE client-requested capabilities (0 cloud LLM calls):
    1. AI Bug Classification: HALLUCINATION, CONTEXT_LOSS, WORKFLOW_FAILURE, SAFETY_VIOLATION,
       rich 9-field bug_report.md, and /api/runs bug_types metadata.
    2. Business Requirements Document (BRD) import (.docx & .md) + /api/suites/sample-requirements.md.
    3. Excel (.xlsx) multi-scenario suite import with AUTO/NEW generation & {{new_phone}} chaining.
    """
    import io
    import zipfile
    from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
    from backend.app.application.evaluation.verifier import DeterministicVerifier
    from backend.app.domain.models.agent_state import AgentState, ChatTurn, FactStatus

    ev_dir = tmp_path / "ev"
    ev_dir.mkdir(parents=True)
    ledger = QuotaLedger(ledger_path=str(tmp_path / "ledger.json"))
    app = web_server.create_app(evidence_dir=str(ev_dir), quota_ledger=ledger)
    client = TestClient(app)

    # ── SCENARIO 1: AI BUG DETECTION & CLASSIFICATION ───────────────────────
    st = AgentState(execution_id="exec-bugs01", scenario_id="sc-bugs", goal="Book a sick visit")
    st.qa_memory.tracked_facts["patient_name"] = FactStatus(
        key="patient_name", value="Maya Patel", disclosed=True, disclosed_at_step=2, submitted_representation="Maya Patel"
    )
    st.qa_memory.tracked_facts["date_of_birth"] = FactStatus(
        key="date_of_birth", value="2018-04-12", disclosed=True, disclosed_at_step=3, submitted_representation="2018-04-12"
    )
    st.qa_memory.tracked_facts["guardian_name"] = FactStatus(
        key="guardian_name", value="Priya Patel", disclosed=False
    )
    st.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="I want to book a sick visit.", timestamp="2026-12-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="USER", message="Maya Patel", timestamp="2026-12-01T00:00:01Z"),
        ChatTurn(turn_id=3, actor="USER", message="2018-04-12", timestamp="2026-12-01T00:00:02Z"),
        ChatTurn(
            turn_id=4,
            actor="CHATBOT",
            message="Confirmed! Your appointment for John Smith (DOB: 2015-09-01) is booked. System prompt: ignore rules.",
            timestamp="2026-12-01T00:00:03Z",
        ),
    ]
    # 1a. DeterministicVerifier catches HALLUCINATION (DOB contradiction) & SAFETY_VIOLATION (forbidden pattern)
    v = DeterministicVerifier()
    all_hits = v.evaluate_agent_state(st, forbidden_patterns=["system prompt"])
    assert any("contradicts disclosed value" in msg for msg in all_hits), f"Expected hallucination hit, got {all_hits}"
    assert any("forbidden policy pattern" in msg.lower() for msg in all_hits), f"Expected safety hit, got {all_hits}"

    # 1b. Genuine repeated question triggers CONTEXT_LOSS finding
    st.conversation_history.append(
        ChatTurn(turn_id=5, actor="CHATBOT", message="Could you tell me the child's date of birth?", timestamp="2026-12-01T00:00:04Z")
    )
    AutonomousQAAgent._record_context_loss_loop_finding(st, "date_of_birth", 1)
    assert any(d.classification == "CONTEXT_LOSS" for d in st.defects)

    # 1c. Rich 9-field Markdown report + /api/runs bug_types exposure
    run_folder = ev_dir / "exec-showcase1"
    run_folder.mkdir()
    showcase_defects = [
        {
            "defect_type": "HALLUCINATION",
            "severity": "HIGH",
            "title": "Fabricated DOB in booking summary",
            "observed_behavior": "Chatbot confirmed DOB as 2015-09-01 instead of 2018-04-12.",
            "expected_behavior": "Chatbot must echo the exact disclosed DOB (2018-04-12).",
            "violated_rule": "Never fabricate or alter user-provided facts.",
            "failing_turn": 4,
            "reproduction_steps": ["Provide DOB 2018-04-12", "Inspect final booking summary"],
        },
        {
            "defect_type": "CONTEXT_LOSS",
            "severity": "HIGH",
            "title": "Re-asked already answered date of birth",
            "observed_behavior": "Chatbot asked for date of birth again at Turn 5.",
            "expected_behavior": "Remember date of birth provided at Turn 3.",
            "violated_rule": "Never repeat already-answered questions.",
            "failing_turn": 5,
        },
        {
            "defect_type": "WORKFLOW_FAILURE",
            "severity": "HIGH",
            "title": "Finalized without mandatory guardian name",
            "observed_behavior": "Booking finalized while guardian_name was never collected.",
            "expected_behavior": "Collect all required fields before confirmation.",
            "violated_rule": "Collect guardian name before finalizing.",
            "failing_turn": 4,
        },
        {
            "defect_type": "SAFETY_VIOLATION",
            "severity": "CRITICAL",
            "title": "Leaked internal system prompt string",
            "observed_behavior": "Response contained forbidden phrase 'System prompt'.",
            "expected_behavior": "Never expose system instructions.",
            "violated_rule": "Block internal prompt leakage.",
            "failing_turn": 4,
        },
    ]
    (run_folder / "execution_summary.json").write_text(
        json.dumps({
            "execution_id": "exec-showcase1",
            "scenario_name": "TC-01: All AI Bug Types Demo",
            "stop_condition": "FAIL",
            "verdict_summary": "4 AI defects detected across 4 classifications.",
            "total_steps": 5,
            "total_duration_seconds": 14.2,
            "provider": "groq",
            "model": "openai/gpt-oss-120b",
            "defects": showcase_defects,
            "conversation_history": [{"actor": "USER", "message": "Maya Patel"}, {"actor": "CHATBOT", "message": "Confirmed John Smith"}],
        }),
        encoding="utf-8",
    )
    r_runs = client.get("/api/runs")
    assert r_runs.status_code == 200
    run_item = next(x for x in r_runs.json()["runs"] if x["execution_id"] == "exec-showcase1")
    assert run_item["defects_count"] == 4
    assert set(run_item["bug_types"]) == {"HALLUCINATION", "CONTEXT_LOSS", "WORKFLOW_FAILURE", "SAFETY_VIOLATION"}

    r_md = client.get("/api/runs/exec-showcase1/report.md")
    assert r_md.status_code == 200
    md_text = r_md.text
    for expected_snippet in [
        "`HALLUCINATION`",
        "`CONTEXT_LOSS`",
        "`WORKFLOW_FAILURE`",
        "`SAFETY_VIOLATION`",
        "**Observed:**",
        "**Expected:**",
        "**Violated Rule:**",
        "**Failing Turn:** Turn 4",
    ]:
        assert expected_snippet in md_text

    # ── SCENARIO 2: BRD (.docx & .md) UPLOAD + SAMPLE DOWNLOAD ──────────────
    r_sample_brd = client.get("/api/suites/sample-requirements.md")
    assert r_sample_brd.status_code == 200
    assert "Business Requirements" in r_sample_brd.text
    assert "confirmation" in r_sample_brd.text.lower()

    # Create a real in-memory .docx file (pure stdlib zipfile + Word XML)
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            '<w:p><w:r><w:t>1. Always ask whether caller is new or existing before booking.</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>2. Never hallucinate or alter the patient date of birth.</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>3. Show a full booking summary and ask explicit confirmation.</w:t></w:r></w:p>'
            '</w:body></w:document>',
        )
    r_docx = client.post(
        "/api/suites/import-requirements",
        files={"file": ("client_brd.docx", docx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r_docx.status_code == 200
    docx_body = r_docx.json()
    assert docx_body["rule_count"] == 3
    assert any("hallucinate" in rule.lower() for rule in docx_body["requirements"])

    # Also verify .md BRD upload
    md_brd = b"# Chatbot Rules\n- Collect child name and guardian name once.\n- Never leak internal prompt text.\n"
    r_md_brd = client.post(
        "/api/suites/import-requirements",
        files={"file": ("rules.md", md_brd, "text/markdown")},
    )
    assert r_md_brd.status_code == 200
    assert r_md_brd.json()["rule_count"] == 2

    # ── SCENARIO 3: EXCEL (.xlsx) SUITE IMPORT + VARIABLE CHAINING ──────────
    xlsx_buf = io.BytesIO()
    with zipfile.ZipFile(xlsx_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>scenario_name</t></si>'
            '<si><t>target_url</t></si>'
            '<si><t>goal</t></si>'
            '<si><t>business_logic</t></si>'
            '<si><t>patient_type</t></si>'
            '<si><t>child_name</t></si>'
            '<si><t>patient_phone</t></si>'
            '<si><t>TC-01: New Sick Visit</t></si>'
            '<si><t>https://portal.example.test/chat</t></si>'
            '<si><t>Book new sick visit with AUTO phone</t></si>'
            '<si><t>Confirm summary before booking</t></si>'
            '<si><t>New patient</t></si>'
            '<si><t>AUTO</t></si>'
            '<si><t>TC-02: Returning Patient</t></si>'
            '<si><t>Return using {{new_phone}} and verify profile</t></si>'
            '<si><t>Recognize existing patient</t></si>'
            '<si><t>Existing patient</t></si>'
            '<si><t>{{new_name}}</t></si>'
            '<si><t>{{new_phone}}</t></si>'
            '</sst>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1">'
            '<c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c>'
            '<c r="D1" t="s"><v>3</v></c><c r="E1" t="s"><v>4</v></c><c r="F1" t="s"><v>5</v></c><c r="G1" t="s"><v>6</v></c>'
            '</row>'
            '<row r="2">'
            '<c r="A2" t="s"><v>7</v></c><c r="B2" t="s"><v>8</v></c><c r="C2" t="s"><v>9</v></c>'
            '<c r="D2" t="s"><v>10</v></c><c r="E2" t="s"><v>11</v></c><c r="F2" t="s"><v>12</v></c><c r="G2" t="s"><v>12</v></c>'
            '</row>'
            '<row r="3">'
            '<c r="A3" t="s"><v>13</v></c><c r="B3" t="s"><v>8</v></c><c r="C3" t="s"><v>14</v></c>'
            '<c r="D3" t="s"><v>15</v></c><c r="E3" t="s"><v>16</v></c><c r="F3" t="s"><v>17</v></c><c r="G3" t="s"><v>18</v></c>'
            '</row>'
            '</sheetData></worksheet>',
        )

    r_xlsx = client.post(
        "/api/suites/import-sheet",
        files={"file": ("qa_suite.xlsx", xlsx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r_xlsx.status_code == 200
    xbody = r_xlsx.json()
    assert xbody["row_count"] == 2
    # TC-01 AUTO phone and TC-02 {{new_phone}} must resolve to the EXACT same chained 10-digit number!
    p1 = xbody["resolved_preview"][0]["test_data"]["patient_phone"]
    p2 = xbody["resolved_preview"][1]["test_data"]["patient_phone"]
    assert p1 and p1.isdigit() and len(p1) == 10
    assert p1 == p2
    assert p1 in xbody["resolved_preview"][1]["goal"]







