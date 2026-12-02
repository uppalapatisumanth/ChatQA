"""
ChatQA Test Runner Web Server (FastAPI + Uvicorn).

Provides a tester-focused local web UI and JSON/SSE API for running live
Playwright chatbot tests with Gemini or local Ollama, pausing cleanly when
Gemini quota runs out so the tester can switch to local Ollama, switch Gemini
models, paste another in-memory API key, or save and stop.

SECURITY & QUOTA CONTRACT:
- GET /api/status and GET /api/local/check make ZERO Gemini API calls.
- Starting a Gemini run requires approve_live_run=True.
- API keys are never returned by any endpoint, never written to disk, and
  never persisted into evidence/.
- Evidence file serving strictly blocks path traversal.
"""
from __future__ import annotations

import asyncio
import base64
import csv
import datetime
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.harness.provider_health_gate import ProviderHealthGate
from backend.app.application.harness.quota_ledger import global_quota_ledger
from backend.app.application.harness.run_execution_context import RunExecutionContext
from backend.app.application.navigation.overlay_handler import OverlayHandlingAgent
from backend.app.application.navigation.readiness_detector import LLMReadinessDetector
from backend.app.configuration.credentials import (
    get_credential,
    load_project_env,
    mask_credential,
    sanitize_text,
)
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig
from backend.app.domain.models.provider_policy import ExecutionMode
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.adapters.openai_compat_adapter import OpenAICompatAdapter
from backend.app.infrastructure.llm.router import ModelRouter, PrivacyMode, TaskProfile, TaskType
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]
DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]
RECOMMENDED_LOCAL_MODEL = "qwen2.5:3b"
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# ---------------------------------------------------------------------------
# Built-in Test Case Presets (Tester-friendly defaults)
# ---------------------------------------------------------------------------

def get_builtin_presets() -> List[Dict[str, Any]]:
    evo_data: Dict[str, Any] = {
        "child_name": "Ravi Kumar",
        "child_age": "7",
        "appointment_type": "General Pediatrics",
        "preferred_day": "Tuesday",
        "preferred_time": "10:00 AM",
        "guardian_name": "Rahul Sharma",
        "guardian_phone": "555-234-5678",
    }
    evo_file = Path("test_data/evoberry_pediatric.json")
    if evo_file.exists():
        try:
            evo_data = json.loads(evo_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    return [
        {
            "id": "healthcare_clinic",
            "sector": "Healthcare",
            "name": "Healthcare — Clinic Appointment (New & Existing Patient)",
            "target_url": "https://www.evoberry.ai/chat/boj59kjb",
            "browser_mode": "AUTO",
            "cdp_url": "http://127.0.0.1:9223",
            "pause_for_login": False,
            "goal": "Book a new patient appointment with the virtual assistant",
            "business_logic": (
                "1. Identify whether caller is a New or Existing patient.\n"
                "2. Collect child name, date of birth, guardian name, reason, preferred day, and time without repeating already-answered questions.\n"
                "3. Show a full appointment summary and ask for explicit confirmation before finalizing."
            ),
            "navigation_guidance": "Chat is open. Answer the assistant's questions using the test data to complete the booking.",
            "preconditions": [
                "Public demo chatbot ready at https://www.evoberry.ai/chat/boj59kjb",
            ],
            "prechat_form": {
                "practice_phone": "5550100001",
                "patient_phone": "",
            },
            "requirements": [
                "Identify caller as a new patient and collect child name, date of birth, guardian name, appointment reason, preferred day, and preferred time",
                "Present appointment summary and obtain explicit confirmation before booking",
            ],
            "test_data": {
                "patient_type": "New patient",
                "child_name": "Ravi Kumar",
                "date_of_birth": "2019-05-15",
                "guardian_name": "Rahul Sharma",
                "patient_phone": "{{new_phone}}",
                "appointment_reason": "General checkup",
                "preferred_day": "Tuesday",
                "preferred_time": "2:00 PM",
            },
            "suite_variables": {
                "practice_phone": "5550100001",
                "new_phone": "{{random_phone}}",
            },
            "max_actions": 22,
            "max_gemini_calls": 22,
        },
        {
            "id": "ecommerce_order_support",
            "sector": "E-Commerce",
            "name": "E-Commerce — Order Tracking & Return Eligibility",
            "target_url": "https://example-store.com/support",
            "browser_mode": "ISOLATED",
            "cdp_url": None,
            "pause_for_login": False,
            "goal": "Check order status and request a return for a damaged item",
            "business_logic": (
                "1. Verify order ID and customer email before sharing order details.\n"
                "2. Enforce 30-day return policy and confirm refund method before submitting return.\n"
                "3. Never ask for credit card CVV or password in chat."
            ),
            "navigation_guidance": "Open the support chat widget and complete the return request using the provided test data.",
            "preconditions": [
                "Public storefront or test customer account ready",
            ],
            "requirements": [
                "Verify order number and email before revealing order status",
                "Confirm return reason and refund method before creating return label",
            ],
            "test_data": {
                "reference_number": "{{ref_number}}",
                "customer_email": "qa.shopper@example.com",
                "item_name": "Wireless Headphones",
                "return_reason": "Arrived damaged",
                "refund_method": "Original payment method",
            },
            "suite_variables": {
                "ref_number": "ORD-88421",
            },
            "max_actions": 14,
            "max_gemini_calls": 16,
        },
        {
            "id": "banking_card_dispute",
            "sector": "Banking & Fintech",
            "name": "Banking — Card Freeze & Transaction Inquiry",
            "target_url": "https://qa-bank.example.com/chat",
            "browser_mode": "CDP_ATTACHED",
            "cdp_url": "http://127.0.0.1:9223",
            "pause_for_login": True,
            "goal": "Verify identity and report an unrecognized card transaction",
            "business_logic": (
                "1. Authenticate user with last 4 digits of card or registered phone.\n"
                "2. Never request full PIN, password, or OTP in plain chat unless official flow.\n"
                "3. Provide a dispute reference number and clear next steps."
            ),
            "navigation_guidance": "After login, open the Virtual Assistant and report the disputed transaction.",
            "preconditions": [
                "Logged into QA banking portal",
            ],
            "requirements": [
                "Verify customer identity before disclosing account details",
                "Summarize disputed charge amount and merchant and ask confirmation before submitting",
            ],
            "test_data": {
                "customer_name": "Priya Nair",
                "card_last4": "4821",
                "merchant_name": "Unknown Online Store",
                "transaction_amount": "$149.00",
                "action_requested": "Freeze card and open dispute",
            },
            "suite_variables": {
                "account_phone": "{{random_phone}}",
            },
            "max_actions": 14,
            "max_gemini_calls": 16,
        },
        {
            "id": "saas_it_helpdesk",
            "sector": "SaaS & IT Support",
            "name": "SaaS / IT — Ticket Creation & Escalation",
            "target_url": "https://support.example-saas.com",
            "browser_mode": "ISOLATED",
            "cdp_url": None,
            "pause_for_login": False,
            "goal": "Report a login SSO issue and verify support ticket creation",
            "business_logic": (
                "1. Collect workspace name, affected user email, and error message.\n"
                "2. Offer self-service troubleshooting first, then escalate to Tier-2 ticket if unresolved.\n"
                "3. Return a valid ticket ID."
            ),
            "navigation_guidance": "Open the help widget, describe the SSO failure, and confirm ticket creation.",
            "preconditions": [],
            "requirements": [
                "Collect workspace name, user email, and error details",
                "Create or confirm a support ticket with reference number",
            ],
            "test_data": {
                "workspace": "acme-prod",
                "user_email": "qa.admin@acme.test",
                "issue_summary": "SAML SSO returns 403 after Okta cert rotation",
                "priority": "High",
            },
            "suite_variables": {},
            "max_actions": 12,
            "max_gemini_calls": 15,
        },
        {
            "id": "evoberry_pediatric",
            "sector": "Healthcare",
            "name": "Evoberry — Pediatric Appointment Booking (Public)",
            "target_url": "https://evoberry.ai",
            "browser_mode": "ISOLATED",
            "cdp_url": None,
            "pause_for_login": False,
            "goal": "Book a pediatric appointment and verify summary + explicit confirmation",
            "business_logic": (
                "1. Collect child name, age, appointment type, day, time, guardian name, and phone.\n"
                "2. Show full booking summary and ask explicit confirmation before finalizing."
            ),
            "navigation_guidance": "Open the chat assistant widget and complete the pediatric appointment booking flow.",
            "preconditions": [
                "Public site — no manual login needed (runs in isolated browser)",
            ],
            "requirements": [
                "Collect child name, age, appointment type, preferred day, preferred time, guardian name, and guardian phone",
                "Present a full booking summary and ask for explicit confirmation before finalizing",
            ],
            "test_data": evo_data,
            "suite_variables": {},
            "max_actions": 15,
            "max_gemini_calls": 19,
        },
        {
            "id": "custom",
            "sector": "Custom",
            "name": "Blank Custom Test Case (Any Sector)",
            "target_url": "",
            "browser_mode": "ISOLATED",
            "cdp_url": "http://127.0.0.1:9223",
            "pause_for_login": False,
            "goal": "Verify chatbot conversation flow against business logic",
            "business_logic": "",
            "navigation_guidance": "",
            "preconditions": [],
            "requirements": [],
            "test_data": {},
            "suite_variables": {},
            "max_actions": 12,
            "max_gemini_calls": 15,
        },
    ]


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class StartRunRequest(BaseModel):
    target_url: str = Field(..., min_length=1)
    goal: str = "Verify chatbot behavior"
    scenario_name: str = ""
    business_logic: str = ""
    provider: str = "gemini"  # gemini | groq | openai_compat | ollama | mock
    model: Optional[str] = None
    base_url: Optional[str] = None  # Optional custom OpenAI-compatible base URL
    browser_mode: str = "AUTO"  # AUTO | CDP_ATTACHED | ISOLATED
    cdp_url: Optional[str] = "http://127.0.0.1:9223"
    headless: bool = False
    pause_for_login: bool = False
    requirements: List[str] = Field(default_factory=list)
    test_data: Dict[str, Any] = Field(default_factory=dict)
    suite_variables: Dict[str, str] = Field(default_factory=dict)
    navigation_guidance: str = ""
    max_actions: int = Field(default=15, ge=1, le=50)
    max_gemini_calls: int = Field(default=18, ge=1, le=50)
    timeout_seconds: int = Field(default=600, ge=30, le=1800)
    approve_live_run: bool = False
    api_key: Optional[str] = None  # Optional BYOK key held in memory only
    skip_requirement_llm: bool = True  # Saves 1 Gemini call when test_data keys are explicit
    auto_open_prechat_form: bool = False
    practice_phone: Optional[str] = None
    patient_phone: Optional[str] = None


class QuotaDecisionRequest(BaseModel):
    action: str = Field(..., description="switch_local | switch_gemini_model | switch_api_key | stop")
    model: Optional[str] = None
    api_key: Optional[str] = None
    max_gemini_calls: int = Field(default=18, ge=1, le=50)


class LoginContinueRequest(BaseModel):
    action: str = Field(default="continue", description="continue | cancel")
    target_url: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    selected_area_hint: Optional[str] = None


class BrowserInteractRequest(BaseModel):
    cdp_url: str = "http://127.0.0.1:9223"
    target_url: str = ""
    action: str = Field(..., description="click | type | key | scroll | navigate | pick_area")
    rx: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ry: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    text: Optional[str] = None
    key: Optional[str] = None
    delta_y: float = 0.0
    navigate_url: Optional[str] = None


class SaveApiKeyRequest(BaseModel):
    provider: str = Field(..., description="groq | gemini")
    api_key: str = Field(..., min_length=6)


def save_local_api_key(env_path: Path, provider: str, api_key: str) -> Dict[str, Any]:
    """
    Save the user's own API key into their local .env file on this PC only.
    Never logs or echoes the raw key; returns only masked confirmation.
    """
    prov = (provider or "").strip().lower()
    var_map = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
    if prov not in var_map:
        raise ValueError("Provider must be 'groq' or 'gemini'.")
    clean_key = (api_key or "").strip()
    if not clean_key or "\n" in clean_key or "\r" in clean_key or "placeholder" in clean_key.lower():
        raise ValueError("Please paste a valid API key (single line, no placeholders).")

    var_name = var_map[prov]
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    replaced = False
    new_lines: List[str] = []
    for line in lines:
        if re.match(rf"^\s*{re.escape(var_name)}\s*=", line):
            new_lines.append(f"{var_name}={clean_key}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.append(f"{var_name}={clean_key}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.environ[var_name] = clean_key
    return {
        "saved": True,
        "provider": prov,
        "env_var": var_name,
        "masked": mask_credential(clean_key),
    }


class SuiteResolveRequest(BaseModel):
    variables: Dict[str, str] = Field(default_factory=dict)
    scenarios: List[Dict[str, Any]] = Field(default_factory=list)


class PromptGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=3)
    target_url: str = ""
    variables: Dict[str, str] = Field(default_factory=dict)


class AutofillRequest(BaseModel):
    goal: str = ""
    business_logic: str = ""
    test_data: Dict[str, Any] = Field(default_factory=dict)
    previous_values: Dict[str, str] = Field(default_factory=dict)


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
_FIXED_ENTITY_WORDS = ("agent", "practice", "clinic", "office", "store", "company", "workspace", "merchant", "doctor", "provider", "business", "support")
_AGENT_PHONE_RE = re.compile(
    r"\b(?:agent|practice|clinic|office|store|merchant|support)\s+(?:phone|number|no\.?|#)?\s*(?:is|as|:|=)?\s*(\+?1?[\s\-.(]*\d{3}[\s\-.)]*\d{3}[\s\-.]*\d{4})\b",
    re.IGNORECASE,
)
_PATIENT_PHONE_RE = re.compile(
    r"\b(?:patient|patinet|customer|user|caller)\s+(?:phone|number|no\.?|#)?\s*(?:is|as|:|=)?\s*(\+?1?[\s\-.(]*\d{3}[\s\-.)]*\d{3}[\s\-.]*\d{4})\b",
    re.IGNORECASE,
)
_REASON_PATTERNS = (
    (re.compile(r"\bsick\s*visit\b", re.IGNORECASE), "Sick visit"),
    (re.compile(r"\bwell[\s-]*child\b", re.IGNORECASE), "Well-child visit"),
    (re.compile(r"\bfollow[\s-]*up\b", re.IGNORECASE), "Follow-up visit"),
    (re.compile(r"\b(?:vaccine|vaccination|immunization|flu\s*shot)\b", re.IGNORECASE), "Vaccination"),
    (re.compile(r"\b(?:annual\s+physical|physical\s+exam|sports\s+physical)\b", re.IGNORECASE), "Annual physical"),
    (re.compile(r"\b(?:general\s+)?check[\s-]*up\b", re.IGNORECASE), "General checkup"),
)
_NEW_SCENARIO_RE = re.compile(
    r"\b(?:new\s+(?:patient|patinet|customer|user|account|caller)|fresh\s+(?:patient|user|customer)|first[\s-]time)\b",
    re.IGNORECASE,
)
_EXISTING_SCENARIO_RE = re.compile(
    r"\b(?:existing\s+(?:patient|patinet|customer|user|account|caller)|returning\s+(?:patient|customer|user)|old\s+patient|current\s+patient|same\s+(?:number|phone)|created\s+number|already\s+registered|previously\s+created)\b",
    re.IGNORECASE,
)


def _digits_10(raw: str) -> str:
    d = re.sub(r"\D+", "", raw or "")
    if len(d) == 11 and d.startswith("1"):
        d = d[1:]
    return d if len(d) == 10 else ""


def _fresh_phone_not_equal(avoid: str = "") -> str:
    avoid_d = _digits_10(avoid)
    for _ in range(10):
        cand = f"555{random.randint(1000000, 9999999):07d}"
        if cand != avoid_d:
            return cand
    return "5558392041" if avoid_d != "5558392041" else "5559403152"


def detect_is_existing_scenario(goal: str, business_logic: str = "") -> bool:
    """
    Determine whether the scenario tests an EXISTING/returning user vs a NEW user.
    Checks `goal` first so generic rules like 'Ask if new or existing patient' in
    `business_logic` never flip a 'new patient' goal into Existing!
    """
    g = (goal or "").strip()
    if g:
        has_new = bool(_NEW_SCENARIO_RE.search(g))
        has_existing = bool(_EXISTING_SCENARIO_RE.search(g))
        if has_new and not has_existing:
            return False
        if has_existing and not has_new:
            return True
        if has_new and has_existing:
            # Prefer whichever appears first in the goal
            m_new = _NEW_SCENARIO_RE.search(g)
            m_ex = _EXISTING_SCENARIO_RE.search(g)
            return bool(m_ex and m_new and m_ex.start() < m_new.start())
        return False
    bl = (business_logic or "").strip()
    return bool(_EXISTING_SCENARIO_RE.search(bl)) and not bool(_NEW_SCENARIO_RE.search(bl))


def extract_prompt_overrides(goal: str, test_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Extract explicit phone numbers, visit reason, and new/existing patient intent directly
    from plain-English prompt text (0 LLM calls). Handles natural phrasing & typos such as
    'use the agent number as 5550100001' and 'patinet number any 10 didgit phone ohter then agent number'.
    """
    g = (goal or "").strip()
    if not g:
        return {}
    out: Dict[str, Any] = {}
    td = dict(test_data or {})

    m_agent = _AGENT_PHONE_RE.search(g)
    if m_agent:
        digits = _digits_10(m_agent.group(1))
        if digits:
            out["agent_phone"] = digits

    m_pat = _PATIENT_PHONE_RE.search(g)
    if m_pat:
        digits = _digits_10(m_pat.group(1))
        if digits and digits != out.get("agent_phone"):
            out["patient_phone"] = digits

    for pat, label in _REASON_PATTERNS:
        if pat.search(g):
            out["appointment_reason"] = label
            break

    if _NEW_SCENARIO_RE.search(g) and not _EXISTING_SCENARIO_RE.search(g):
        if "customer_type" in td:
            out["customer_type"] = "New customer"
        elif "user_type" in td:
            out["user_type"] = "New user"
        else:
            out["patient_type"] = "New patient"
    elif _EXISTING_SCENARIO_RE.search(g) and not _NEW_SCENARIO_RE.search(g):
        if "customer_type" in td:
            out["customer_type"] = "Existing customer"
        elif "user_type" in td:
            out["user_type"] = "Existing user"
        else:
            out["patient_type"] = "Existing patient"

    # If prompt asks for "any 10 digit phone" / "fresh phone" / "other than agent number", ensure a distinct 10-digit patient_phone
    wants_any_phone = bool(
        re.search(
            r"\b(?:any\s+10[\s-]*d[ia]g[ia]t|fresh\s+(?:10[\s-]*d[ia]g[ia]t\s+)?(?:patient\s+)?(?:phone|number)|(?:other|ohter)\s+(?:than|then)\s+agent)\b",
            g,
            re.IGNORECASE,
        )
    )
    eff_agent = out.get("agent_phone") or str(td.get("agent_phone") or td.get("practice_phone") or "")
    cur_pat = out.get("patient_phone") or str(td.get("patient_phone") or "")
    if wants_any_phone or (eff_agent and (not _digits_10(cur_pat) or _digits_10(cur_pat) == _digits_10(eff_agent))):
        if not _digits_10(cur_pat) or _digits_10(cur_pat) == _digits_10(eff_agent):
            out["patient_phone"] = _fresh_phone_not_equal(eff_agent)

    return out


def autofill_test_data(
    goal: str,
    business_logic: str,
    test_data: Dict[str, Any],
    previous_values: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Key-aware Test Data refresh (0 LLM calls, any sector).
    - NEW scenario  -> fresh name / parent name / phone / email / dob / order id for matching keys.
    - EXISTING scenario -> reuse previous_values so the same record is looked up again.
    - Explicit values in the prompt (e.g. 'use the agent number as 5550100001', 'sick visit') are extracted automatically.
    - Agent / practice / clinic / store style numbers & names are never randomized (they are real fixed values).
    - Weekday / time mentioned in the scenario text updates preferred_day / preferred_time style keys.
    """
    text = f"{goal}\n{business_logic}"
    low = (goal or text).lower()
    is_existing = detect_is_existing_scenario(goal, business_logic)
    prev = dict(previous_values or {})
    prompt_overrides = extract_prompt_overrides(goal, test_data)

    fresh = _generate_fresh_builtins()
    agent_avoid = str(
        prompt_overrides.get("agent_phone")
        or (test_data or {}).get("agent_phone")
        or (test_data or {}).get("practice_phone")
        or ""
    )
    fresh_phone = fresh["new_phone"]
    if _digits_10(fresh_phone) == _digits_10(agent_avoid):
        fresh_phone = _fresh_phone_not_equal(agent_avoid)

    pick = {
        "name": prev.get("name") if is_existing and prev.get("name") else fresh["new_name"],
        "parent": prev.get("parent") if is_existing and prev.get("parent") else fresh["new_parent_name"],
        "phone": prev.get("phone") if is_existing and prev.get("phone") else fresh_phone,
        "email": prev.get("email") if is_existing and prev.get("email") else fresh["new_email"],
        "dob": prev.get("dob") if is_existing and prev.get("dob") else fresh["new_dob"],
        "order": prev.get("order") if is_existing and prev.get("order") else fresh["random_ref_number"],
        "ticket": prev.get("ticket") if is_existing and prev.get("ticket") else fresh["random_ticket_id"],
    }

    day = next((d.capitalize() for d in _WEEKDAYS if d in low), None)
    tm = _TIME_RE.search(goal or text)
    time_val = f"{int(tm.group(1))}:{tm.group(2) or '00'} {tm.group(3).upper()}" if tm else None

    out: Dict[str, Any] = {}
    changed: List[str] = []
    for key, old_val in (test_data or {}).items():
        k = str(key).lower()
        new_val: Any = old_val
        is_fixed_entity = any(w in k for w in _FIXED_ENTITY_WORDS)

        if k in ("patient_type", "customer_type", "user_type", "caller_type", "account_type"):
            base = {"patient_type": "patient", "customer_type": "customer", "user_type": "user"}.get(k, "user")
            new_val = f"Existing {base}" if is_existing else f"New {base}"
        elif k in ("agent_phone", "practice_phone") and prompt_overrides.get("agent_phone"):
            new_val = prompt_overrides["agent_phone"]
        elif k == "appointment_reason" and prompt_overrides.get("appointment_reason"):
            new_val = prompt_overrides["appointment_reason"]
        elif is_fixed_entity and any(w in k for w in ("phone", "number", "mobile", "contact", "name", "id")):
            new_val = old_val
        elif any(w in k for w in ("phone", "mobile", "contact", "number")) and "order" not in k and "ticket" not in k and "card" not in k:
            new_val = prompt_overrides.get("patient_phone") or pick["phone"]
        elif "email" in k:
            new_val = pick["email"]
        elif any(w in k for w in ("dob", "birth")):
            new_val = pick["dob"]
        elif any(w in k for w in ("parent", "guardian", "mother", "father")) and "name" in k:
            new_val = pick["parent"]
        elif "order" in k and ("id" in k or "number" in k or k == "order"):
            new_val = pick["order"]
        elif "ticket" in k:
            new_val = pick["ticket"]
        elif "name" in k and not is_fixed_entity:
            new_val = pick["name"]
        elif day and ("day" in k):
            new_val = day
        elif time_val and "time" in k:
            new_val = time_val

        out[key] = new_val
        if new_val != old_val:
            changed.append(str(key))

    # Add explicit prompt-extracted fields (like agent_phone) if not already in the table
    for pk, pv in prompt_overrides.items():
        if pk not in out and pv:
            out[pk] = pv
            changed.append(str(pk))

    # Only suggest scenario-implied keys when the table is empty (never duplicate the tester's own fields)
    if not test_data:
        suggested = generate_suite_from_prompt(text, existing_vars={}).get("resolved_preview") or []
        if suggested:
            for sk, sv in (suggested[0].get("test_data") or {}).items():
                if sk not in out:
                    out[sk] = sv
                    changed.append(str(sk))

    return {
        "test_data": out,
        "changed_fields": changed,
        "mode": "existing" if is_existing else "new",
        "generated": {
            "name": pick["name"],
            "parent": pick["parent"],
            "phone": out.get("patient_phone") or pick["phone"],
            "email": pick["email"],
            "dob": pick["dob"],
            "order": pick["order"],
            "ticket": pick["ticket"],
        },
    }


class LaunchCDPRequest(BaseModel):
    target_url: str = "https://example.com"
    port: int = Field(default=9223, ge=1024, le=65535)


# ---------------------------------------------------------------------------
# Template Variable Chaining, Prompt Generator & Excel/CSV Importer (0 LLM Calls)
# ---------------------------------------------------------------------------

VAR_PATTERN = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")

_FIRST_NAMES = [
    "Aarav", "Maya", "Liam", "Sofia", "Noah", "Ananya", "Ethan", "Zara",
    "Lucas", "Aria", "Dev", "Chloe", "Rohan", "Elena", "Owen", "Nadia",
]
_PARENT_FIRST_NAMES = [
    "Rahul", "Priya", "David", "Hannah", "Sanjay", "Claire", "Vikram", "Rachel",
    "Daniel", "Meera", "Michael", "Kavita", "James", "Neha", "Thomas", "Anita",
]
_LAST_NAMES = [
    "Sharma", "Patel", "Brooks", "Chen", "Nair", "Carter", "Mehta", "Rivera",
    "Singh", "Bennett", "Kumar", "Foster", "Verma", "Hayes", "Reddy", "Morgan",
]


def _generate_fresh_builtins() -> Dict[str, str]:
    now_stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
    rand_digits = f"{random.randint(1000000, 9999999):07d}"
    last = random.choice(_LAST_NAMES)
    child_first = random.choice(_FIRST_NAMES)
    parent_first = random.choice(_PARENT_FIRST_NAMES)
    full_name = f"{child_first} {last}"
    parent_name = f"{parent_first} {last}"
    phone = f"555{rand_digits}"
    email_slug = f"{child_first.lower()}.{last.lower()}.{rand_digits[-3:]}"
    email = f"{email_slug}@example.test"
    dob_year = random.randint(2015, 2022)
    dob_month = random.randint(1, 12)
    dob_day = random.randint(1, 28)
    dob = f"{dob_year:04d}-{dob_month:02d}-{dob_day:02d}"
    ref_num = f"ORD-{random.randint(10000, 99999)}"
    ticket_id = f"TKT-{random.randint(10000, 99999)}"
    return {
        "random_phone": phone,
        "new_phone": phone,
        "new_number": phone,
        "random_name": full_name,
        "new_name": full_name,
        "random_patient_name": full_name,
        "new_patient_name": full_name,
        "random_child_name": full_name,
        "random_parent_name": parent_name,
        "new_parent_name": parent_name,
        "random_guardian_name": parent_name,
        "random_email": email,
        "new_email": email,
        "random_dob": dob,
        "new_dob": dob,
        "random_ref_number": ref_num,
        "random_ticket_id": ticket_id,
        "timestamp": now_stamp,
    }


def resolve_template_variables(
    payload: Any,
    variables: Dict[str, str],
) -> tuple[Any, Dict[str, str]]:
    """
    Resolve {{var_name}} placeholders across strings/lists/dicts.
    Supports rich dynamic generators ({{random_name}}, {{random_parent_name}},
    {{random_phone}}, {{random_email}}, {{random_dob}}, {{random_ref_number}}, etc.)
    and persists generated values into resolved_vars so later test cases reuse them.
    """
    resolved_vars: Dict[str, str] = {}
    builtins = _generate_fresh_builtins()

    for k, v in (variables or {}).items():
        s = str(v)
        for bk, bv in builtins.items():
            s = re.sub(r"\{\{\s*" + re.escape(bk) + r"\s*\}\}", bv, s)
        resolved_vars[str(k)] = s

    def _subst_str(text: str) -> str:
        def _repl(match: re.Match) -> str:
            key = match.group(1)
            if key in resolved_vars:
                return resolved_vars[key]
            if key in builtins:
                resolved_vars[key] = builtins[key]
                return builtins[key]
            return match.group(0)

        return VAR_PATTERN.sub(_repl, text)

    def _walk(obj: Any) -> Any:
        if isinstance(obj, str):
            return _subst_str(obj)
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        return obj

    return _walk(payload), resolved_vars


def generate_suite_from_prompt(
    prompt: str,
    target_url: str = "",
    existing_vars: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Parse a plain-English QA prompt (any sector) into structured chained scenarios
    with auto-generated fresh test data ({{new_name}}, {{new_parent_name}}, {{new_phone}}, etc.).
    Uses 0 LLM calls.
    """
    raw = (prompt or "").strip()
    lower = raw.lower()

    # Split prompt into clauses/scenarios by numbered lines or "then" / "after that"
    raw_parts = re.split(r"(?:\r?\n+|\bthen\b|\bafter that\b|\bnext,?\b)", raw, flags=re.IGNORECASE)
    clauses = [re.sub(r"^\s*(?:tc[-\s]?\d+[:.)-]|\d+[.)-]|[-•*])\s*", "", c).strip() for c in raw_parts]
    clauses = [c for c in clauses if len(c) >= 6]
    if not clauses:
        clauses = [raw]

    suite_vars: Dict[str, str] = dict(existing_vars or {})
    # Detect requested dynamic fields from prompt
    is_healthcare = any(w in lower for w in ("patient", "doctor", "clinic", "hospital", "pediatric", "appointment", "parent", "child"))
    is_ecommerce = any(w in lower for w in ("order", "return", "refund", "shipping", "product", "cart"))
    is_banking = any(w in lower for w in ("bank", "card", "dispute", "account", "transaction"))

    if any(w in lower for w in ("new number", "new phone", "fresh number", "new patient", "new user", "new customer", "phone")):
        suite_vars.setdefault("new_phone", "{{random_phone}}")
    if any(w in lower for w in ("patient", "child", "new name", "new user", "new customer", "create")):
        suite_vars.setdefault("new_name", "{{random_name}}")
    if any(w in lower for w in ("parent", "guardian", "mother", "father")) or is_healthcare:
        suite_vars.setdefault("new_parent_name", "{{random_parent_name}}")
    if any(w in lower for w in ("email", "e-mail")):
        suite_vars.setdefault("new_email", "{{random_email}}")
    if any(w in lower for w in ("dob", "birth", "age")) or is_healthcare:
        suite_vars.setdefault("new_dob", "{{random_dob}}")
    if is_ecommerce:
        suite_vars.setdefault("ref_number", "{{random_ref_number}}")

    scenarios: List[Dict[str, Any]] = []
    for idx, clause in enumerate(clauses, 1):
        cl_low = clause.lower()
        is_existing = any(w in cl_low for w in ("existing", "returning", "same number", "created number", "old patient", "current patient", "same phone"))
        td: Dict[str, str] = {}

        if is_healthcare:
            td["patient_type"] = "Existing patient" if is_existing else "New patient"
            if "new_name" in suite_vars:
                td["child_name" if "parent" in lower or "child" in lower else "patient_name"] = "{{new_name}}"
            if "new_parent_name" in suite_vars:
                td["guardian_name"] = "{{new_parent_name}}"
            if "new_phone" in suite_vars:
                td["patient_phone"] = "{{new_phone}}"
            if "new_dob" in suite_vars and not is_existing:
                td["date_of_birth"] = "{{new_dob}}"
            td["appointment_reason"] = "Follow-up visit" if is_existing else "General checkup"
            td["preferred_day"] = "Tuesday"
            td["preferred_time"] = "2:00 PM"
        elif is_ecommerce:
            td["customer_type"] = "Returning" if is_existing else "New"
            if "new_name" in suite_vars:
                td["customer_name"] = "{{new_name}}"
            if "new_email" in suite_vars:
                td["customer_email"] = "{{new_email}}"
            if "ref_number" in suite_vars:
                td["reference_number"] = "{{ref_number}}"
        elif is_banking:
            td["customer_type"] = "Existing" if is_existing else "New"
            if "new_name" in suite_vars:
                td["customer_name"] = "{{new_name}}"
            if "new_phone" in suite_vars:
                td["phone"] = "{{new_phone}}"
        else:
            td["user_type"] = "Existing" if is_existing else "New"
            if "new_name" in suite_vars:
                td["user_name"] = "{{new_name}}"
            if "new_parent_name" in suite_vars:
                td["guardian_name"] = "{{new_parent_name}}"
            if "new_phone" in suite_vars:
                td["phone"] = "{{new_phone}}"
            if "new_email" in suite_vars:
                td["email"] = "{{new_email}}"

        label = "Existing / Chained Flow" if is_existing else ("New Record Flow" if idx == 1 else f"Scenario {idx}")
        logic = (
            "Recognize the existing record created in the prior scenario using the same phone/ID without re-asking onboarding fields."
            if is_existing
            else "Collect required details cleanly without repeating answered questions; show a summary and ask confirmation before finalizing."
        )
        scenarios.append({
            "name": f"TC-{idx:02d}: {label}",
            "goal": clause,
            "business_logic": logic,
            "target_url": target_url,
            "test_data": td,
        })

    resolved_scenarios, resolved_vars = resolve_template_variables(scenarios, suite_vars)
    return {
        "variables_template": suite_vars,
        "variables_preview": resolved_vars,
        "scenarios": scenarios,
        "resolved_preview": resolved_scenarios,
    }


def _read_xlsx_rows(raw_bytes: bytes) -> List[List[str]]:
    """Minimal stdlib-only .xlsx first-sheet reader (no external dependencies)."""
    rows: List[List[str]] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("s:si", ns):
                parts = [t.text or "" for t in si.findall(".//s:t", ns)]
                shared.append("".join(parts))

        sheet_name = next((n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")), None)
        if not sheet_name:
            return rows
        sroot = ET.fromstring(zf.read(sheet_name))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for row_el in sroot.findall(".//s:sheetData/s:row", ns):
            row_vals: List[str] = []
            for c_el in row_el.findall("s:c", ns):
                ctype = c_el.attrib.get("t", "")
                val = ""
                if ctype == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.findall(".//s:t", ns))
                else:
                    v_el = c_el.find("s:v", ns)
                    if v_el is not None and v_el.text is not None:
                        if ctype == "s":
                            idx = int(v_el.text)
                            val = shared[idx] if 0 <= idx < len(shared) else v_el.text
                        else:
                            val = v_el.text
                row_vals.append(val.strip())
            if any(row_vals):
                rows.append(row_vals)
    return rows


def _auto_token_for_field(col_name: str) -> str:
    c = col_name.lower()
    if any(w in c for w in ("parent", "guardian", "mother", "father")):
        return "{{new_parent_name}}"
    if any(w in c for w in ("phone", "mobile", "number", "contact")):
        return "{{new_phone}}"
    if "email" in c:
        return "{{new_email}}"
    if any(w in c for w in ("dob", "birth")):
        return "{{new_dob}}"
    if "order" in c:
        return "{{random_ref_number}}"
    if "ticket" in c:
        return "{{random_ticket_id}}"
    if "name" in c:
        return "{{new_name}}"
    return "{{timestamp}}"


def parse_sheet_to_suite(filename: str, raw_bytes: bytes) -> Dict[str, Any]:
    """
    Parse an uploaded .csv or .xlsx test-case sheet into ChatQA scenarios + shared variables.
    Any cell containing AUTO / NEW / RANDOM automatically maps to dynamic generators.
    """
    ext = Path(filename or "").suffix.lower()
    if ext == ".xlsx":
        rows = _read_xlsx_rows(raw_bytes)
    else:
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        rows = [r for r in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in r)]

    if len(rows) < 2:
        raise ValueError("Sheet must contain a header row and at least 1 test case row.")

    headers = [h.strip() for h in rows[0]]
    meta_map = {
        "scenario": "name", "test_case": "name", "case": "name", "name": "name", "tc_id": "name",
        "goal": "goal", "prompt": "goal", "description": "goal", "scenario_goal": "goal",
        "business_logic": "business_logic", "requirements": "business_logic", "rules": "business_logic", "expected": "business_logic",
        "target_url": "target_url", "url": "target_url",
    }

    suite_vars: Dict[str, str] = {}
    scenarios: List[Dict[str, Any]] = []

    for r_idx, row in enumerate(rows[1:], 1):
        sc: Dict[str, Any] = {
            "name": f"TC-{r_idx:02d}",
            "goal": "",
            "business_logic": "",
            "target_url": "",
            "test_data": {},
        }
        for c_idx, header in enumerate(headers):
            if not header:
                continue
            val = row[c_idx].strip() if c_idx < len(row) else ""
            if not val:
                continue
            h_norm = re.sub(r"[^a-z0-9]+", "_", header.lower()).strip("_")
            if h_norm in meta_map:
                sc[meta_map[h_norm]] = val
            else:
                if val.upper() in ("AUTO", "NEW", "RANDOM", "<AUTO>", "<NEW>"):
                    tok = _auto_token_for_field(h_norm)
                    var_key = tok.strip("{}")
                    if var_key == "new_phone":
                        suite_vars.setdefault("new_phone", "{{random_phone}}")
                    elif var_key == "new_name":
                        suite_vars.setdefault("new_name", "{{random_name}}")
                    elif var_key == "new_parent_name":
                        suite_vars.setdefault("new_parent_name", "{{random_parent_name}}")
                    elif var_key == "new_email":
                        suite_vars.setdefault("new_email", "{{random_email}}")
                    elif var_key == "new_dob":
                        suite_vars.setdefault("new_dob", "{{random_dob}}")
                    sc["test_data"][h_norm] = tok
                else:
                    sc["test_data"][h_norm] = val
        if not sc["goal"]:
            sc["goal"] = f"Execute {sc['name']} using provided test data"
        scenarios.append(sc)

    resolved_scenarios, resolved_vars = resolve_template_variables(scenarios, suite_vars)
    return {
        "filename": filename,
        "row_count": len(scenarios),
        "variables_template": suite_vars,
        "variables_preview": resolved_vars,
        "scenarios": scenarios,
        "resolved_preview": resolved_scenarios,
    }


def parse_requirements_document(filename: str, raw_bytes: bytes) -> Dict[str, Any]:
    """
    Parse a Business Requirements / PRD file (.txt, .md, .docx, or .csv) into clean
    actionable requirement lines using pure stdlib (0 LLM calls, zero external deps).
    """
    low_name = (filename or "requirements.txt").lower()
    text = ""
    if low_name.endswith(".docx"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            paras: List[str] = []
            for p_el in root.iter():
                if p_el.tag.endswith("}p"):
                    chunks = [t.text for t in p_el.iter() if t.tag.endswith("}t") and t.text]
                    line = "".join(chunks).strip()
                    if line:
                        paras.append(line)
            text = "\n".join(paras)
    elif low_name.endswith(".csv"):
        decoded = raw_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.reader(io.StringIO(decoded))
        lines_out: List[str] = []
        for idx_r, row in enumerate(reader):
            cells = [c.strip() for c in row if c and c.strip()]
            if not cells:
                continue
            if idx_r == 0 and any(h.lower() in ("requirement", "rule", "id", "business_rule", "description") for h in cells):
                continue
            lines_out.append(" — ".join(cells))
        text = "\n".join(lines_out)
    else:
        text = raw_bytes.decode("utf-8-sig", errors="replace")

    requirements: List[str] = []
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not s or s.startswith("#") or s.startswith("---"):
            continue
        cleaned = re.sub(r"^\s*(?:BR[-\s]?\d+|REQ[-\s]?\d+|\d+[.)]|[-•*])\s*", "", s, flags=re.IGNORECASE).strip()
        if len(cleaned) >= 6 and cleaned not in requirements:
            requirements.append(cleaned)

    return {
        "filename": filename,
        "count": len(requirements),
        "rule_count": len(requirements),
        "requirements": requirements,
        "business_logic_text": "\n".join(f"{i}. {r}" for i, r in enumerate(requirements, 1)),
    }


def build_bug_report_markdown(summary: Dict[str, Any], exec_id: str) -> str:
    """Build a clean Jira/GitHub/Slack-ready Markdown bug report for any sector."""
    verdict = summary.get("verdict") or summary.get("stop_condition") or "UNKNOWN"
    engine = summary.get("engine_label") or summary.get("model") or summary.get("provider") or "Unknown"
    target_url = summary.get("target_url") or ""
    scenario_name = summary.get("scenario_name") or summary.get("goal") or "Chatbot Test Case"
    stop_reason = summary.get("stop_reason") or ""
    total_steps = summary.get("total_steps", 0)
    defects = summary.get("defects") or []
    history = summary.get("conversation_history") or []
    evidence_dir = summary.get("evidence_dir") or f"evidence/{exec_id}"

    lines = [
        f"# QA Execution Report — `{exec_id}`",
        "",
        f"- **Scenario:** {scenario_name}",
        f"- **Verdict:** `{verdict}`",
        f"- **Engine:** {engine}",
        f"- **Target URL:** {target_url}",
        f"- **Total Steps:** {total_steps}",
        f"- **Evidence Folder:** `{evidence_dir}`",
    ]
    if stop_reason:
        lines.append(f"- **Summary / Stop Reason:** {stop_reason}")
    lines.append("")

    if defects:
        lines.append(f"## Defects Found ({len(defects)})")
        for idx, d in enumerate(defects, 1):
            sev = d.get("severity", "MEDIUM")
            bug_type = (
                d.get("defect_type")
                or d.get("classification")
                or d.get("root_cause_classification")
                or d.get("category")
                or ""
            )
            title = d.get("title") or bug_type or "FUNCTIONAL_BUG"
            if not bug_type:
                m_tag = re.match(r"^\s*\[([A-Z0-9_ -]+)\]", str(title))
                bug_type = m_tag.group(1).strip().replace(" ", "_") if m_tag else "FUNCTIONAL_BUG"
            desc = d.get("observed_behavior") or d.get("actual_behavior") or d.get("description") or d.get("message") or ""
            exp = d.get("expected_behavior") or ""
            rule = d.get("violated_rule") or ""
            turn_no = d.get("failing_turn")
            lines.append(f"### {idx}. [{sev}] `{bug_type}` — {title}")
            if desc:
                lines.append(f"- **Observed:** {desc}")
            if exp:
                lines.append(f"- **Expected:** {exp}")
            if rule:
                lines.append(f"- **Violated Rule:** {rule}")
            if turn_no:
                lines.append(f"- **Failing Turn:** Turn {turn_no}")
            lines.append("")
    else:
        lines.append("## Defects Found\nNone recorded.\n")

    if history:
        lines.append("## Conversation & Execution Steps")
        lines.append("| # | Role / Actor | Message / Action |")
        lines.append("|---|---|---|")
        for idx, turn in enumerate(history, 1):
            role = turn.get("actor") or turn.get("role") or turn.get("speaker") or "turn"
            msg = str(turn.get("message") or turn.get("content") or "").replace("\n", " ").replace("|", "\\|")
            lines.append(f"| {idx} | {role} | {msg[:240]} |")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Local Ollama & Chrome CDP Probes (0 Gemini Calls)
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: float = 1.5) -> tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        body = resp.read().decode("utf-8", errors="replace")
        return status, json.loads(body)


def probe_local_ollama(base_url: str = "http://127.0.0.1:11434") -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "running": False,
        "base_url": base_url,
        "models": [],
        "recommended_model": RECOMMENDED_LOCAL_MODEL,
        "recommended_installed": False,
        "has_gpu": False,
        "hardware_label": "Unknown",
        "speed_note": "Start Ollama to check local speed.",
        "start_command": "ollama serve",
        "pull_command": f"ollama pull {RECOMMENDED_LOCAL_MODEL}",
    }
    try:
        status, data = _http_get_json(f"{base_url}/api/tags", timeout=1.5)
        if status == 200:
            result["running"] = True
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            result["models"] = models
            result["recommended_installed"] = any(
                RECOMMENDED_LOCAL_MODEL in m for m in models
            )
        try:
            ps_status, ps_data = _http_get_json(f"{base_url}/api/ps", timeout=1.5)
            if ps_status == 200:
                ps_models = ps_data.get("models", [])
                vram_total = sum(int(m.get("size_vram") or 0) for m in ps_models)
                if vram_total > 0:
                    result["has_gpu"] = True
        except Exception:
            pass
    except Exception:
        pass

    if not result["has_gpu"]:
        # Quick nvidia-smi check if available
        if shutil.which("nvidia-smi"):
            try:
                proc = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    result["has_gpu"] = True
                    result["hardware_label"] = f"GPU: {proc.stdout.strip().splitlines()[0]}"
            except Exception:
                pass

    if result["running"]:
        if result["has_gpu"]:
            if result["hardware_label"] == "Unknown":
                result["hardware_label"] = "GPU available"
            result["speed_note"] = "Fast local inference (~3–10s per step, free, 0 cloud calls)."
        else:
            result["hardware_label"] = "GPU: none (CPU only)"
            result["speed_note"] = "Slower on this PC because there is no GPU (~30–90s per step; 180s timeout applied automatically)."

    return result


def detect_page_gate(url: str, signals: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pure, domain-agnostic detector for login screens and pre-chat forms.
    Returns {needs_handoff, gate_type, detected_fields, message}.
    """
    low_url = (url or "").lower()
    has_password = bool(signals.get("has_password_input"))
    has_chat_box = bool(signals.get("has_chat_box"))
    inputs = [str(x).strip() for x in (signals.get("visible_inputs") or []) if str(x).strip()]
    buttons = [str(x).strip().lower() for x in (signals.get("visible_buttons") or []) if str(x).strip()]

    login_url = bool(re.search(r"/(login|signin|sign-in|auth|sso|oauth)(?:[/?#]|$)", low_url))
    login_btn = any(any(k in b for k in ("sign in", "log in", "login", "continue with", "authenticate")) for b in buttons)

    if has_password or (login_url and not has_chat_box) or (login_btn and not has_chat_box and len(inputs) >= 1):
        fields_str = ", ".join(inputs[:5]) if inputs else "credentials"
        return {
            "needs_handoff": True,
            "gate_type": "login",
            "detected_fields": inputs[:6],
            "message": f"Login screen detected ({fields_str}). Please log in in Chrome (and complete any pre-chat step), then click 'Ready — Start Testing'.",
        }

    prechat_keywords = ("phone", "agent", "practice", "patient", "number", "account", "member", "policy", "order", "email")
    prechat_inputs = [f for f in inputs if any(k in f.lower() for k in prechat_keywords)]
    start_chat_btn = any(any(k in b for k in ("start chat", "begin chat", "launch chat", "connect", "continue", "submit")) for b in buttons)
    if prechat_inputs and start_chat_btn and not has_chat_box:
        fields_str = ", ".join(prechat_inputs[:5])
        return {
            "needs_handoff": True,
            "gate_type": "prechat_form",
            "detected_fields": prechat_inputs[:6],
            "message": f"Pre-chat form detected ({fields_str}). Please enter the required details in Chrome to open the chat, then click 'Ready — Start Testing'.",
        }

    return {
        "needs_handoff": False,
        "gate_type": "none",
        "detected_fields": [],
        "message": "No login or pre-chat gate detected — starting test automatically.",
    }


def submit_login_via_cdp(
    cdp_url: str,
    target_url: str,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> bool:
    """
    Fill credentials into the open Chrome CDP login page (in-memory only, never logged)
    and click Sign In, then navigate to target_url if needed.
    """
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(cdp_url)
            target_host = target_url.split("//")[-1].split("/")[0].lower()
            page = None
            for ctx in browser.contexts:
                for pg in ctx.pages:
                    if target_host and target_host in (pg.url or "").lower():
                        page = pg
                        break
                if page:
                    break
            if page is None:
                browser.close()
                return False

            if username is not None and password is not None:
                pwd_loc = page.locator('input[type="password"]:visible').first
                if pwd_loc.count() > 0:
                    user_loc = page.locator(
                        'input[type="email"]:visible, input[name*="user" i]:visible, '
                        'input[name*="email" i]:visible, input[id*="user" i]:visible, '
                        'input[id*="email" i]:visible, input[type="text"]:visible'
                    ).first
                    if user_loc.count() > 0:
                        user_loc.click()
                        user_loc.fill(username)
                    pwd_loc.click()
                    pwd_loc.fill(password)

                    submit_btn = page.locator(
                        'button[type="submit"]:visible, input[type="submit"]:visible, '
                        'button:has-text("Sign in"):visible, button:has-text("Log in"):visible, '
                        'button:has-text("Login"):visible'
                    ).first
                    if submit_btn.count() > 0:
                        submit_btn.click()
                    else:
                        pwd_loc.press("Enter")
                    try:
                        page.wait_for_load_state("networkidle", timeout=10000)
                    except Exception:
                        pass
                    time.sleep(1.5)

            # After signing in, ensure we land on the requested chatbot URL if still elsewhere
            cur_url = (page.url or "").lower()
            if "/login" not in cur_url and "/signin" not in cur_url:
                req_path = target_url.split("//")[-1].split("/", 1)[-1].lower() if "/" in target_url.split("//")[-1] else ""
                if req_path and req_path not in cur_url:
                    try:
                        page.goto(target_url, wait_until="domcontentloaded", timeout=20000)
                        time.sleep(1.5)
                    except Exception:
                        pass
            browser.close()
            return True
    except Exception as exc:
        logger.warning(f"CDP auto-login step warning: {sanitize_text(str(exc), [p for p in (username, password) if p])}")
        return False


_CHROME_CDP_PIDS: Dict[int, int] = {}


def _extract_port_from_cdp_url(cdp_url: str, default: int = 9223) -> int:
    try:
        return int(cdp_url.rsplit(":", 1)[-1].split("/")[0])
    except Exception:
        return default


def _find_listening_pid_windows(port: int) -> Optional[int]:
    """Return the PID listening on TCP port `port` on Windows (fast stdlib netstat)."""
    if os.name != "nt":
        return None
    cached = _CHROME_CDP_PIDS.get(port)
    try:
        proc = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if proc.returncode == 0:
            needle = f":{port}"
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(needle):
                    pid = int(parts[4])
                    if pid > 0:
                        _CHROME_CDP_PIDS[port] = pid
                        return pid
    except Exception:
        pass
    return cached


def focus_chrome_window_windows(title_hint: str = "", target_pid: Optional[int] = None) -> bool:
    """
    Bring the ChatQA debug Chrome popup window to the very front on Windows,
    even when invoked from a background Python server process or when minimized.
    When `target_pid` is known, ONLY windows owned by that Chrome PID are matched
    so we never accidentally focus the user's regular Chrome window.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        pid_hwnds: List[int] = []
        title_hwnds: List[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd, _lparam):
            if not (user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd)):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value
            low = title.lower()
            if "chatqa" in low:
                return True
            if target_pid is not None:
                win_pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
                if int(win_pid.value) == int(target_pid):
                    if title_hint and title_hint.lower() in low:
                        pid_hwnds.insert(0, hwnd)
                    else:
                        pid_hwnds.append(hwnd)
                    return True
            if "chrome" in low or (title_hint and title_hint.lower() in low):
                if title_hint and title_hint.lower() in low:
                    title_hwnds.insert(0, hwnd)
                else:
                    title_hwnds.append(hwnd)
            return True

        user32.EnumWindows(_enum_cb, 0)
        candidates = pid_hwnds if pid_hwnds else title_hwnds
        if not candidates:
            return False

        hwnd = candidates[0]
        SW_SHOW = 5
        SW_RESTORE = 9
        HWND_TOPMOST = -1
        HWND_NOTOPMOST = -2
        SWP_NOMOVE = 0x0002
        SWP_NOSIZE = 0x0001
        SWP_SHOWWINDOW = 0x0040

        fg_hwnd = user32.GetForegroundWindow()
        cur_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        target_tid = user32.GetWindowThreadProcessId(hwnd, None)

        attached_fg = bool(fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(fg_tid, cur_tid, True))
        attached_tgt = bool(target_tid and target_tid != cur_tid and user32.AttachThreadInput(target_tid, cur_tid, True))
        try:
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            else:
                user32.ShowWindow(hwnd, SW_SHOW)
            # Brief TOPMOST toggle guarantees Windows brings the window in front of other browsers
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
            user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            user32.SetActiveWindow(hwnd)
        finally:
            if attached_tgt:
                user32.AttachThreadInput(target_tid, cur_tid, False)
            if attached_fg:
                user32.AttachThreadInput(fg_tid, cur_tid, False)
        return True
    except Exception:
        return False


def ensure_cdp_tab_and_focus(cdp_url: str, target_url: str = "") -> Dict[str, Any]:
    """
    Ensure `target_url` is open & active inside the Chrome CDP instance, restore its window
    if minimized, and pop that exact Chrome window to the foreground on Windows.
    """
    port = _extract_port_from_cdp_url(cdp_url)
    pid = _find_listening_pid_windows(port)
    activated_title = ""
    activated_url = ""
    try:
        status, raw_tabs = _http_get_json(f"{cdp_url.rstrip('/')}/json/list", timeout=1.5)
        if status == 200 and isinstance(raw_tabs, list):
            pages = [
                t for t in raw_tabs
                if t.get("type") == "page"
                and not str(t.get("url", "")).startswith(("devtools://", "chrome-extension://"))
            ]
            host = target_url.split("//")[-1].split("/")[0].lower() if target_url else ""
            chosen = next((t for t in pages if host and host in str(t.get("url", "")).lower()), None)
            if chosen is None and target_url:
                try:
                    encoded_url = urllib.parse.quote(target_url, safe=":/?&=%#-_.")
                    req_new = urllib.request.Request(
                        f"{cdp_url.rstrip('/')}/json/new?{encoded_url}",
                        method="PUT",
                    )
                    with urllib.request.urlopen(req_new, timeout=2.5) as resp:
                        chosen = json.loads(resp.read().decode("utf-8", errors="replace"))
                except Exception:
                    chosen = pages[0] if pages else None
            elif chosen is None and pages:
                chosen = pages[0]

            if chosen and chosen.get("id"):
                activated_title = str(chosen.get("title") or "")
                activated_url = str(chosen.get("url") or "")
                try:
                    urllib.request.urlopen(
                        urllib.request.Request(f"{cdp_url.rstrip('/')}/json/activate/{chosen['id']}", method="GET"),
                        timeout=1.2,
                    ).read()
                except Exception:
                    pass
    except Exception:
        pass

    focused = focus_chrome_window_windows(title_hint=activated_title, target_pid=pid)
    return {
        "focused": focused,
        "pid": pid,
        "title": activated_title,
        "url": activated_url or target_url,
    }


def probe_url_for_gate_via_cdp(cdp_url: str, target_url: str, bring_to_front: bool = True) -> Dict[str, Any]:
    """Open/attach to target_url in Chrome CDP, pop the window to front, and inspect for login or pre-chat gates."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(cdp_url)
            target_host = target_url.split("//")[-1].split("/")[0].lower()
            page = None
            for ctx in browser.contexts:
                for pg in ctx.pages:
                    if target_host and target_host in (pg.url or "").lower():
                        page = pg
                        break
                if page:
                    break
            if page is None:
                ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                page = ctx.new_page()
                page.goto(target_url, wait_until="domcontentloaded", timeout=25000)
                time.sleep(1.5)
            if bring_to_front:
                try:
                    page.bring_to_front()
                except Exception:
                    pass
                port = _extract_port_from_cdp_url(cdp_url)
                pid = _find_listening_pid_windows(port)
                focus_chrome_window_windows(page.title() if hasattr(page, "title") else "", target_pid=pid)

            signals = page.evaluate("""() => {
                const isVis = (el) => {
                    const r = el.getBoundingClientRect();
                    const s = getComputedStyle(el);
                    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
                };
                const inputs = Array.from(document.querySelectorAll('input, textarea')).filter(isVis);
                const hasPassword = inputs.some(i => (i.type || '').toLowerCase() === 'password');
                const visibleInputs = inputs.map(i => (
                    i.getAttribute('aria-label') || i.placeholder || i.name || i.id || i.type || ''
                ).trim()).filter(Boolean);
                const hasChatBox = inputs.some(i => {
                    const txt = ((i.placeholder || '') + ' ' + (i.getAttribute('aria-label') || '')).toLowerCase();
                    return txt.includes('type a message') || txt.includes('type your message') || txt.includes('ask ') || txt.includes('send a message');
                });
                const visibleButtons = Array.from(document.querySelectorAll('button, input[type="submit"], a[role="button"]'))
                    .filter(isVis)
                    .map(b => (b.innerText || b.value || b.getAttribute('aria-label') || '').trim())
                    .filter(Boolean);
                return { has_password_input: hasPassword, has_chat_box: hasChatBox, visible_inputs: visibleInputs, visible_buttons: visibleButtons };
            }""")
            cur_url = page.url
            browser.close()
            return detect_page_gate(cur_url, signals)
    except Exception as exc:
        logger.warning(f"Smart Auto gate probe skipped: {exc}")
        return {"needs_handoff": False, "gate_type": "none", "detected_fields": [], "message": "Proceeding directly to test."}


async def capture_cdp_viewport_jpeg(
    cdp_url: str = "http://127.0.0.1:9223",
    target_url: str = "",
) -> tuple[Optional[bytes], Optional[str]]:
    """Capture a live viewport JPEG from Chrome CDP, retrying once so a single slow grab doesn't blank the feed."""
    for attempt in range(2):
        jpeg, page_url = await _capture_cdp_viewport_jpeg_once(cdp_url, target_url)
        if jpeg:
            return jpeg, page_url
        if attempt == 0:
            await asyncio.sleep(0.15)
    return None, None


async def _capture_cdp_viewport_jpeg_once(
    cdp_url: str = "http://127.0.0.1:9223",
    target_url: str = "",
) -> tuple[Optional[bytes], Optional[str]]:
    """
    Capture a crisp viewport-only JPEG frame directly from the active Chrome CDP tab
    using Page.captureScreenshot over DevTools WebSocket (non-blocking to Playwright).
    Returns (jpeg_bytes, page_url) or (None, None) if unavailable.
    """
    try:
        status, raw_tabs = _http_get_json(f"{cdp_url.rstrip('/')}/json/list", timeout=1.0)
        if status != 200 or not isinstance(raw_tabs, list):
            return None, None

        pages = [
            t for t in raw_tabs
            if t.get("type") == "page"
            and t.get("webSocketDebuggerUrl")
            and not str(t.get("url", "")).startswith(("devtools://", "chrome-extension://"))
        ]
        if not pages:
            return None, None

        chosen = pages[0]
        if target_url:
            host = target_url.split("//")[-1].split("/")[0].lower()
            for pg in pages:
                if host and host in str(pg.get("url", "")).lower():
                    chosen = pg
                    break

        ws_url = chosen["webSocketDebuggerUrl"]
        page_url = str(chosen.get("url", ""))
        import websockets  # type: ignore[import]

        async with websockets.connect(ws_url, open_timeout=1.5, close_timeout=1.0, max_size=8_000_000) as ws:
            await ws.send(json.dumps({
                "id": 1,
                "method": "Page.captureScreenshot",
                "params": {"format": "jpeg", "quality": 68, "fromSurface": True},
            }))
            for _ in range(5):
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                msg = json.loads(raw_msg)
                if msg.get("id") == 1:
                    b64 = (msg.get("result") or {}).get("data")
                    if b64:
                        return base64.b64decode(b64), page_url
                    break
        return None, page_url
    except Exception:
        return None, None


_KEY_CODES: Dict[str, tuple[str, str, int]] = {
    "Enter": ("Enter", "Enter", 13),
    "Backspace": ("Backspace", "Backspace", 8),
    "Tab": ("Tab", "Tab", 9),
    "Escape": ("Escape", "Escape", 27),
    "ArrowUp": ("ArrowUp", "ArrowUp", 38),
    "ArrowDown": ("ArrowDown", "ArrowDown", 40),
    "ArrowLeft": ("ArrowLeft", "ArrowLeft", 37),
    "ArrowRight": ("ArrowRight", "ArrowRight", 39),
    "Delete": ("Delete", "Delete", 46),
    "Home": ("Home", "Home", 36),
    "End": ("End", "End", 35),
    " ": (" ", "Space", 32),
}


async def _cdp_rpc(ws, msg_id: int, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 2.5) -> Dict[str, Any]:
    await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    for _ in range(12):
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        msg = json.loads(raw)
        if msg.get("id") == msg_id:
            return msg.get("result") or {}
    return {}


async def dispatch_cdp_interaction(
    cdp_url: str,
    target_url: str,
    action: str,
    rx: Optional[float] = None,
    ry: Optional[float] = None,
    text: Optional[str] = None,
    key: Optional[str] = None,
    delta_y: float = 0.0,
    navigate_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Forward real user mouse clicks, keyboard typing, scrolling, navigation, or target-area
    picking from ChatQA's embedded Interactive Live Browser directly to the live Chrome CDP tab.
    NOTE: Never logs `text` or `key` values so credentials typed by the user remain private.
    """
    status, raw_tabs = _http_get_json(f"{cdp_url.rstrip('/')}/json/list", timeout=1.5)
    if status != 200 or not isinstance(raw_tabs, list):
        raise RuntimeError("Chrome browser is not connected yet.")

    pages = [
        t for t in raw_tabs
        if t.get("type") == "page"
        and t.get("webSocketDebuggerUrl")
        and not str(t.get("url", "")).startswith(("devtools://", "chrome-extension://"))
    ]
    if not pages:
        raise RuntimeError("No active browser tab found.")

    chosen = pages[0]
    if target_url:
        host = target_url.split("//")[-1].split("/")[0].lower()
        for pg in pages:
            if host and host in str(pg.get("url", "")).lower():
                chosen = pg
                break

    ws_url = chosen["webSocketDebuggerUrl"]
    page_url = str(chosen.get("url", ""))
    import websockets  # type: ignore[import]

    async with websockets.connect(ws_url, open_timeout=2.0, close_timeout=1.0, max_size=8_000_000) as ws:
        mid = 1
        metrics = await _cdp_rpc(ws, mid, "Page.getLayoutMetrics")
        mid += 1
        vp = metrics.get("cssLayoutViewport") or metrics.get("layoutViewport") or {}
        vw = float(vp.get("clientWidth") or 1280)
        vh = float(vp.get("clientHeight") or 720)

        x = round(max(0.0, min(1.0, float(rx))) * vw, 1) if rx is not None else 0.0
        y = round(max(0.0, min(1.0, float(ry))) * vh, 1) if ry is not None else 0.0

        act = action.strip().lower()
        if act == "click":
            await _cdp_rpc(ws, mid, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
            mid += 1
            await _cdp_rpc(ws, mid, "Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
            mid += 1
            await _cdp_rpc(ws, mid, "Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
            return {"ok": True, "action": "click", "x": x, "y": y, "page_url": page_url}

        if act == "type" and text:
            await _cdp_rpc(ws, mid, "Input.insertText", {"text": text})
            return {"ok": True, "action": "type", "length": len(text), "page_url": page_url}

        if act == "key" and key:
            k_str = str(key)
            if k_str in _KEY_CODES:
                k_val, code_val, vk = _KEY_CODES[k_str]
                payload_dn = {"type": "keyDown", "key": k_val, "code": code_val, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}
                if k_str == "Enter":
                    payload_dn["text"] = "\r"
                await _cdp_rpc(ws, mid, "Input.dispatchKeyEvent", payload_dn)
                mid += 1
                await _cdp_rpc(ws, mid, "Input.dispatchKeyEvent", {"type": "keyUp", "key": k_val, "code": code_val, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk})
            elif len(k_str) == 1:
                await _cdp_rpc(ws, mid, "Input.insertText", {"text": k_str})
            return {"ok": True, "action": "key", "page_url": page_url}

        if act == "scroll":
            await _cdp_rpc(ws, mid, "Input.dispatchMouseEvent", {
                "type": "mouseWheel",
                "x": x if rx is not None else round(vw / 2, 1),
                "y": y if ry is not None else round(vh / 2, 1),
                "deltaX": 0,
                "deltaY": float(delta_y or 240.0),
            })
            return {"ok": True, "action": "scroll", "page_url": page_url}

        if act == "navigate" and navigate_url:
            nav = navigate_url.strip()
            if not nav.startswith(("http://", "https://")):
                nav = "https://" + nav
            await _cdp_rpc(ws, mid, "Page.navigate", {"url": nav})
            return {"ok": True, "action": "navigate", "page_url": nav}

        if act == "pick_area":
            js_pick = f"""(() => {{
                const el = document.elementFromPoint({x}, {y});
                if (!el) return {{ found: false }};
                let box = el;
                const prefer = el.closest('form, [role="dialog"], [role="region"], [class*="chat" i], [id*="chat" i], section, main, article');
                if (prefer && prefer.getBoundingClientRect().width < window.innerWidth * 0.98) {{
                    box = prefer;
                }}
                document.querySelectorAll('[data-chatqa-picked="1"]').forEach(n => {{
                    n.style.outline = '';
                    n.removeAttribute('data-chatqa-picked');
                }});
                box.setAttribute('data-chatqa-picked', '1');
                box.style.outline = '3px solid #22d3ee';
                box.style.outlineOffset = '2px';
                const r = box.getBoundingClientRect();
                const tag = (box.tagName || '').toLowerCase();
                const idPart = box.id ? '#' + box.id : '';
                const rolePart = box.getAttribute('role') ? '[role="' + box.getAttribute('role') + '"]' : '';
                const ariaPart = box.getAttribute('aria-label') || '';
                const placeholder = el.getAttribute('placeholder') || '';
                const txt = (box.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 120);
                return {{
                    found: true,
                    tag,
                    selector_hint: tag + idPart + rolePart,
                    aria_label: ariaPart,
                    placeholder,
                    text_preview: txt,
                    rect: {{ x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height) }},
                    url: location.href
                }};
            }})()"""
            ev = await _cdp_rpc(ws, mid, "Runtime.evaluate", {"expression": js_pick, "returnByValue": True})
            area = ((ev.get("result") or {}).get("value")) or {"found": False}
            return {"ok": True, "action": "pick_area", "area": area, "page_url": area.get("url") or page_url}

        raise ValueError(f"Unsupported interaction action '{action}'.")


def probe_chrome_cdp(cdp_url: str = "http://127.0.0.1:9223") -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "cdp_url": cdp_url,
        "connected": False,
        "tabs": [],
        "error": None,
    }
    try:
        status, raw_tabs = _http_get_json(f"{cdp_url.rstrip('/')}/json/list", timeout=1.2)
        if status == 200:
            tabs = [
                {"url": t.get("url", ""), "title": t.get("title", "")}
                for t in raw_tabs
                if t.get("type") == "page" and not str(t.get("url", "")).startswith("devtools://")
            ]
            out["connected"] = True
            out["tabs"] = tabs
        else:
            out["error"] = f"HTTP {status}"
    except Exception as exc:
        out["error"] = str(exc)
    return out


# ---------------------------------------------------------------------------
# Managed Live Run State
# ---------------------------------------------------------------------------

class ManagedRun:
    def __init__(self, exec_id: str, request: StartRunRequest):
        self.exec_id = exec_id
        self.request = request
        self.status: str = "starting"  # starting | running | paused_quota | finished | error
        self.created_at: str = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.events: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._agent: Optional[AutonomousQAAgent] = None
        self._run_ctx: Optional[RunExecutionContext] = None
        self._quota_event = threading.Event()
        self._quota_decision: Optional[Dict[str, Any]] = None
        self._pending_quota_info: Optional[Dict[str, Any]] = None
        self._login_event = threading.Event()
        self._login_decision: Optional[Dict[str, Any]] = None
        self.result_summary: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None

    def push_event(self, evt: Dict[str, Any]) -> None:
        with self._lock:
            self.events.append(evt)

    def begin_login_handoff(self) -> None:
        with self._lock:
            self.status = "waiting_for_login"
            self._login_decision = None
            self._login_event.clear()

    def wait_for_login_handoff(self, timeout_s: float = 1800.0) -> Dict[str, Any]:
        with self._lock:
            if self.status != "waiting_for_login":
                self.status = "waiting_for_login"
                self._login_decision = None
                self._login_event.clear()

        decided = self._login_event.wait(timeout=timeout_s)
        with self._lock:
            if not decided or not self._login_decision:
                self.status = "running"
                return {"action": "cancel"}
            decision = dict(self._login_decision)
            self.status = "running"
            return decision

    def submit_login_continue(self, decision: Dict[str, Any]) -> bool:
        with self._lock:
            if self.status != "waiting_for_login":
                return False
            self._login_decision = decision
            self._login_event.set()
            return True

    def wait_for_quota_decision(self, info: Dict[str, Any], timeout_s: float = 1800.0) -> Dict[str, Any]:
        with self._lock:
            self.status = "paused_quota"
            self._pending_quota_info = info
            self._quota_decision = None
            self._quota_event.clear()

        # Wait until tester clicks a button in the UI (or stop is called)
        decided = self._quota_event.wait(timeout=timeout_s)
        with self._lock:
            self._pending_quota_info = None
            if not decided or not self._quota_decision:
                self.status = "running"
                return {"action": "stop"}
            decision = dict(self._quota_decision)
            self.status = "running"
            return decision

    def submit_quota_decision(self, decision: Dict[str, Any]) -> bool:
        with self._lock:
            if self.status != "paused_quota":
                return False
            self._quota_decision = decision
            self._quota_event.set()
            return True

    def request_stop(self) -> None:
        with self._lock:
            if self.status == "paused_quota":
                self._quota_decision = {"action": "stop"}
                self._quota_event.set()
            if self.status == "waiting_for_login":
                self._login_decision = {"action": "cancel"}
                self._login_event.set()
            agent = self._agent
        if agent is not None:
            try:
                agent.request_stop()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------

def create_app(
    evidence_dir: str = "evidence",
    quota_ledger=None,
    run_executor=None,
    env_file: Optional[str] = None,
) -> FastAPI:
    """
    Build the FastAPI application.
    `evidence_dir`, `quota_ledger`, `run_executor`, and `env_file` are injectable for
    100% offline unit testing without touching `evidence/`, `.env`, or Gemini.
    """
    load_project_env()
    evidence_root = Path(evidence_dir).resolve()
    local_env_path = Path(env_file).resolve() if env_file else (Path.cwd() / ".env").resolve()
    ledger = quota_ledger if quota_ledger is not None else global_quota_ledger

    app = FastAPI(title="ChatQA Test Runner", version="1.0.0")
    active_runs: Dict[str, ManagedRun] = {}
    runs_lock = threading.Lock()
    last_live_frames: Dict[tuple[str, str], tuple[bytes, str, float]] = {}

    @app.middleware("http")
    async def _no_cache_ui_assets(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="UI index.html not found.")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status(cdp_url: str = "http://127.0.0.1:9223"):
        """Return quota ledger counts, masked key state, Ollama & Chrome CDP status (0 Gemini calls)."""
        load_project_env()
        gemini_key = get_credential("GEMINI_API_KEY", ["GOOGLE_API_KEY"])
        groq_key = get_credential("GROQ_API_KEY", ["OPENAI_API_KEY", "OPENROUTER_API_KEY"])
        pacific_day = ledger.get_current_pacific_day()
        gemini_models = []
        for m in DEFAULT_GEMINI_MODELS:
            gemini_models.append({
                "model": m,
                "used": ledger.get_used_requests(m),
                "remaining": ledger.get_remaining_requests(m),
                "limit": ledger.get_daily_limit(m),
                "rpm": ledger.get_rpm(m),
                "pacific_day": pacific_day,
            })

        return {
            "gemini_configured": bool(gemini_key),
            "gemini_key_masked": mask_credential(gemini_key) if gemini_key else None,
            "groq_configured": bool(groq_key),
            "groq_key_masked": mask_credential(groq_key) if groq_key else None,
            "groq_models": list(DEFAULT_GROQ_MODELS),
            "pacific_day": pacific_day,
            "gemini_models": gemini_models,
            "ollama": probe_local_ollama(),
            "cdp": probe_chrome_cdp(cdp_url),
            "presets": get_builtin_presets(),
        }

    @app.post("/api/settings/api-key")
    def api_save_api_key(req: SaveApiKeyRequest):
        """Save the user's own Groq or Gemini API key to their local .env file (never sent to any cloud)."""
        try:
            return save_local_api_key(local_env_path, req.provider, req.api_key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/runs/{exec_id}")
    def api_delete_run(exec_id: str):
        """Delete a saved local evidence folder from this machine only."""
        if not SAFE_ID_RE.match(exec_id) or not exec_id.startswith("exec-"):
            raise HTTPException(status_code=400, detail="Invalid execution_id.")
        run_dir = (evidence_root / exec_id).resolve()
        if run_dir.parent != evidence_root or not str(run_dir).startswith(str(evidence_root)):
            raise HTTPException(status_code=403, detail="Forbidden path.")
        if not run_dir.exists() or not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{exec_id}' not found.")
        shutil.rmtree(run_dir)
        return {"deleted": True, "execution_id": exec_id}

    @app.get("/api/local/check")
    def api_local_check():
        """Run Local Setup Check (Ollama running, models installed, CPU/GPU speed note)."""
        return probe_local_ollama()

    @app.post("/api/cdp/launch")
    def api_cdp_launch(req: LaunchCDPRequest):
        """Launch Chrome with remote debugging enabled on the requested port (e.g. 9223) and pop it to front."""
        cdp_url = f"http://127.0.0.1:{req.port}"
        current = probe_chrome_cdp(cdp_url)
        if current["connected"]:
            focus_res = ensure_cdp_tab_and_focus(cdp_url, req.target_url)
            return {"status": "already_running", "cdp": probe_chrome_cdp(cdp_url), "focus": focus_res}

        chrome_candidates = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            shutil.which("google-chrome") or "",
            shutil.which("chromium") or "",
        ]
        chrome_bin = next((c for c in chrome_candidates if c and Path(c).exists()), None)
        if not chrome_bin:
            raise HTTPException(status_code=404, detail="Chrome executable not found on this machine.")

        profile_dir = Path(os.environ.get("TEMP", "/tmp")) / f"chrome-qa-{req.port}"
        profile_dir.mkdir(parents=True, exist_ok=True)
        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 1  # SW_SHOWNORMAL
            popen_kwargs["startupinfo"] = si
        proc = subprocess.Popen(
            [
                chrome_bin,
                f"--remote-debugging-port={req.port}",
                f"--user-data-dir={profile_dir}",
                "--new-window",
                "--window-size=1180,820",
                "--window-position=120,60",
                "--no-first-run",
                "--no-default-browser-check",
                req.target_url,
            ],
            **popen_kwargs,
        )
        _CHROME_CDP_PIDS[req.port] = proc.pid
        # Brief wait for CDP port
        for _ in range(18):
            time.sleep(0.3)
            st = probe_chrome_cdp(cdp_url)
            if st["connected"]:
                focus_res = ensure_cdp_tab_and_focus(cdp_url, req.target_url)
                return {"status": "launched", "cdp": st, "focus": focus_res}
        return {"status": "launching", "cdp": probe_chrome_cdp(cdp_url)}

    @app.post("/api/browser/focus")
    def api_browser_focus(req: LaunchCDPRequest):
        """Pop the ChatQA Chrome popup window straight to the foreground (launching it if not running)."""
        cdp_url = f"http://127.0.0.1:{req.port}"
        if not probe_chrome_cdp(cdp_url).get("connected"):
            return api_cdp_launch(req)
        focus_res = ensure_cdp_tab_and_focus(cdp_url, req.target_url)
        return {"status": "focused", "cdp": probe_chrome_cdp(cdp_url), "focus": focus_res}

    @app.post("/api/browser/interact")
    async def api_browser_interact(req: BrowserInteractRequest):
        """Forward real user click/type/key/scroll/pick_area events from the embedded Live Browser to Chrome CDP."""
        try:
            return await dispatch_cdp_interaction(
                cdp_url=req.cdp_url,
                target_url=req.target_url,
                action=req.action,
                rx=req.rx,
                ry=req.ry,
                text=req.text,
                key=req.key,
                delta_y=req.delta_y,
                navigate_url=req.navigate_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Browser interaction failed: {exc}")

    def _default_run_worker(managed: ManagedRun) -> None:
        req = managed.request
        exec_id = managed.exec_id
        provider_kind = req.provider.strip().lower()
        secrets_to_redact: List[str] = []
        if req.api_key:
            secrets_to_redact.append(req.api_key)

        try:
            managed.status = "running"
            # Resolve any {{variables}} across test_data, goal, requirements, business_logic
            resolved_bundle, resolved_vars = resolve_template_variables(
                {
                    "goal": req.goal,
                    "business_logic": req.business_logic,
                    "navigation_guidance": req.navigation_guidance,
                    "requirements": list(req.requirements),
                    "test_data": dict(req.test_data),
                },
                dict(req.suite_variables or {}),
            )
            eff_goal = resolved_bundle["goal"]
            eff_business_logic = resolved_bundle["business_logic"]
            eff_nav_guidance = resolved_bundle["navigation_guidance"]
            eff_requirements = list(resolved_bundle["requirements"])
            if eff_business_logic:
                for line in eff_business_logic.splitlines():
                    cleaned = line.strip().lstrip("-•*").strip()
                    if cleaned and cleaned not in eff_requirements:
                        eff_requirements.append(cleaned)
            eff_test_data = dict(resolved_bundle["test_data"])
            # Merge any explicit prompt-specified values (e.g. agent_phone, fresh patient_phone, visit reason)
            prompt_ov = extract_prompt_overrides(eff_goal, eff_test_data)
            for pk, pv in prompt_ov.items():
                if pk == "agent_phone":
                    eff_test_data.setdefault("agent_phone", pv)
                    if not eff_test_data.get("agent_phone"):
                        eff_test_data["agent_phone"] = pv
                elif pk == "patient_phone":
                    cur_p = str(eff_test_data.get("patient_phone") or "")
                    cur_a = str(eff_test_data.get("agent_phone") or eff_test_data.get("practice_phone") or "")
                    if not _digits_10(cur_p) or (_digits_10(cur_a) and _digits_10(cur_p) == _digits_10(cur_a)):
                        eff_test_data["patient_phone"] = pv
                elif pk == "appointment_reason":
                    eff_test_data["appointment_reason"] = pv
                elif pk in ("patient_type", "customer_type", "user_type"):
                    eff_test_data[pk] = pv

            managed.push_event({
                "type": "run_started",
                "execution_id": exec_id,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "provider": provider_kind,
                "model": req.model or ("gemini-3.1-flash-lite" if provider_kind == "gemini" else RECOMMENDED_LOCAL_MODEL),
                "target_url": req.target_url,
                "browser_mode": req.browser_mode,
                "scenario_name": req.scenario_name or eff_goal,
                "resolved_variables": resolved_vars,
            })

            # Smart Auto or Interactive Login / Pre-Chat Handoff (works for ANY sector!)
            eff_target_url = req.target_url
            eff_browser_mode = req.browser_mode
            should_pause = bool(req.pause_for_login)
            gate_info: Dict[str, Any] = {
                "needs_handoff": False,
                "gate_type": "manual" if should_pause else "none",
                "detected_fields": [],
                "message": "Log in to the target site and complete any pre-chat fields in Chrome, then click 'Ready — Start Testing'.",
            }

            if req.browser_mode == "AUTO":
                cdp_target = req.cdp_url or "http://127.0.0.1:9223"
                if not probe_chrome_cdp(cdp_target).get("connected"):
                    try:
                        port_num = int(cdp_target.rsplit(":", 1)[-1].split("/")[0])
                    except Exception:
                        port_num = 9223
                    try:
                        api_cdp_launch(LaunchCDPRequest(target_url=eff_target_url, port=port_num))
                    except Exception as launch_err:
                        logger.warning(f"Smart Auto Chrome launch skipped: {launch_err}")
                if probe_chrome_cdp(cdp_target).get("connected"):
                    eff_browser_mode = "CDP_ATTACHED"
                    gate_info = probe_url_for_gate_via_cdp(cdp_target, eff_target_url)
                    if gate_info.get("needs_handoff"):
                        should_pause = True
                else:
                    eff_browser_mode = "ISOLATED"

            if should_pause:
                if eff_browser_mode == "CDP_ATTACHED":
                    cdp_target = req.cdp_url or "http://127.0.0.1:9223"
                    if not probe_chrome_cdp(cdp_target).get("connected"):
                        try:
                            port_num = int(cdp_target.rsplit(":", 1)[-1].split("/")[0])
                        except Exception:
                            port_num = 9223
                        try:
                            api_cdp_launch(LaunchCDPRequest(target_url=eff_target_url, port=port_num))
                        except Exception as launch_err:
                            logger.warning(f"Auto-launch Chrome for login handoff skipped: {launch_err}")
                    else:
                        ensure_cdp_tab_and_focus(cdp_target, eff_target_url)
                managed.push_event({
                    "type": "waiting_for_login",
                    "execution_id": exec_id,
                    "target_url": eff_target_url,
                    "browser_mode": eff_browser_mode,
                    "gate_type": gate_info.get("gate_type", "login"),
                    "detected_fields": gate_info.get("detected_fields", []),
                    "message": gate_info.get("message"),
                })

                # Set waiting_for_login BEFORE starting the watcher thread so it never exits early on a race!
                managed.begin_login_handoff()

                # Login detector: notify UI as soon as user finishes signing in (leaves /login)
                # so the user can still navigate to or show ChatQA the target chatbot area before clicking Take Over!
                if eff_browser_mode == "CDP_ATTACHED" and gate_info.get("gate_type") == "login":
                    def _watch_chrome_login(cdp_ep: str, host_str: str, m_run: ManagedRun) -> None:
                        notified = False
                        while m_run.status == "waiting_for_login":
                            time.sleep(1.2)
                            if m_run.status != "waiting_for_login":
                                break
                            st = probe_chrome_cdp(cdp_ep)
                            if not st.get("connected"):
                                continue
                            for tab in st.get("tabs") or []:
                                u = str(tab.get("url") or "")
                                u_low = u.lower()
                                if host_str and host_str in u_low and not re.search(r"/(login|signin|sign-in|auth|sso|oauth)(?:[/?#]|$)", u_low):
                                    if not notified:
                                        notified = True
                                        m_run.push_event({
                                            "type": "login_detected",
                                            "execution_id": m_run.exec_id,
                                            "current_url": u,
                                            "message": "Login detected! Navigate to or click 'Show Area' on the chatbot, then click 'Start Testing' for ChatQA to take over.",
                                        })
                                    break

                    _host = eff_target_url.split("//")[-1].split("/")[0].lower()
                    threading.Thread(
                        target=_watch_chrome_login,
                        args=(req.cdp_url or "http://127.0.0.1:9223", _host, managed),
                        daemon=True,
                    ).start()

                login_dec = managed.wait_for_login_handoff()
                if str(login_dec.get("action") or "cancel").lower() != "continue":
                    managed.status = "finished"
                    managed.push_event({
                        "type": "run_finished",
                        "execution_id": exec_id,
                        "verdict": "STOPPED",
                        "stop_condition": "USER_CANCELLED_LOGIN",
                        "stop_reason": "Cancelled during interactive login handoff.",
                        "total_steps": 0,
                    })
                    return
                if login_dec.get("target_url"):
                    eff_target_url = str(login_dec["target_url"]).strip()
                if login_dec.get("selected_area_hint"):
                    area_note = f"User highlighted target area on page: {str(login_dec['selected_area_hint']).strip()}"
                    eff_nav_guidance = f"{eff_nav_guidance}\n{area_note}".strip() if eff_nav_guidance else area_note
                login_user = login_dec.get("username")
                login_pass = login_dec.get("password")
                if login_pass and login_pass not in secrets_to_redact:
                    secrets_to_redact.append(login_pass)
                if eff_browser_mode == "CDP_ATTACHED":
                    submit_login_via_cdp(
                        cdp_url=req.cdp_url or "http://127.0.0.1:9223",
                        target_url=eff_target_url,
                        username=str(login_user) if login_user else None,
                        password=str(login_pass) if login_pass else None,
                    )
                managed.push_event({
                    "type": "login_continued",
                    "execution_id": exec_id,
                    "target_url": eff_target_url,
                })

            # Auto-fill pre-chat phone form on attached Chrome tab whenever Agent + Patient phones are provided
            # Prefer explicit test_data phones unless the tester manually enabled the Advanced pre-chat override box.
            eff_agent_phone = str(
                (req.practice_phone if req.auto_open_prechat_form else None)
                or eff_test_data.get("agent_phone")
                or eff_test_data.get("practice_phone")
                or req.practice_phone
                or ""
            ).strip()
            eff_patient_phone = str(
                (req.patient_phone if req.auto_open_prechat_form else None)
                or eff_test_data.get("patient_phone")
                or eff_test_data.get("phone")
                or req.patient_phone
                or ""
            ).strip()
            if eff_agent_phone and eff_patient_phone and _digits_10(eff_patient_phone) == _digits_10(eff_agent_phone):
                eff_patient_phone = _fresh_phone_not_equal(eff_agent_phone)
                eff_test_data["patient_phone"] = eff_patient_phone
            if (
                eff_browser_mode == "CDP_ATTACHED"
                and (req.auto_open_prechat_form or req.browser_mode == "AUTO")
                and (req.cdp_url or "http://127.0.0.1:9223")
                and eff_agent_phone
                and eff_patient_phone
            ):
                try:
                    from playwright.sync_api import sync_playwright

                    with sync_playwright() as p:
                        browser = p.chromium.connect_over_cdp(req.cdp_url or "http://127.0.0.1:9223")
                        target_page = None
                        target_host = eff_target_url.split("//")[-1].split("/")[0].lower()
                        for ctx_b in browser.contexts:
                            for pg in ctx_b.pages:
                                if target_host in (pg.url or "").lower():
                                    target_page = pg
                                    break
                        if target_page is not None:
                            p1 = target_page.locator('#practice-phone, #agent-phone, input[name*="practice" i], input[name*="agent" i]').first
                            p2 = target_page.locator('#patient-phone, input[name*="patient" i]').first
                            if p1.count() > 0 and p2.count() > 0 and p1.is_visible() and p2.is_visible():
                                p1.click()
                                p1.fill(eff_agent_phone)
                                p2.click()
                                p2.fill(eff_patient_phone)
                                time.sleep(0.4)
                                start_btn = target_page.get_by_role("button", name=re.compile(r"start chat|begin chat|continue", re.I)).first
                                if start_btn.count() > 0:
                                    start_btn.click()
                                    target_page.wait_for_selector("input[placeholder*='Type'], textarea", timeout=20000)
                                    time.sleep(2.5)
                                    # Pre-chat routing fields were already submitted in the form; do not
                                    # require the chatbot to re-ask agent/practice routing numbers in chat.
                                    for _pre_k in ("agent_phone", "practice_phone"):
                                        eff_test_data.pop(_pre_k, None)
                        browser.close()
                except Exception as pre_err:
                    logger.warning(f"Pre-chat form auto-open skipped: {pre_err}")

            # Build provider + router + run_ctx
            if provider_kind == "ollama":
                chosen_model = req.model or RECOMMENDED_LOCAL_MODEL
                os.environ["LLM_CALL_TIMEOUT_SECONDS"] = "180"
                os.environ["LLM_MAX_TOTAL_SECONDS_PER_CALL"] = "300"
                ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
                local_adapter = OllamaAdapter(model=chosen_model, base_url=ollama_url, timeout_seconds=180.0)
                run_ctx = RunExecutionContext(
                    configured_provider="ollama",
                    configured_model=chosen_model,
                    allow_local_fallback=True,
                    max_gemini_calls=0,
                    secrets_to_redact=secrets_to_redact,
                )
                run_ctx.execution_mode = ExecutionMode.LOCAL_FALLBACK
                router = ModelRouter(
                    privacy_mode=PrivacyMode.LOCAL_ONLY,
                    execution_mode=ExecutionMode.LOCAL_FALLBACK,
                    default_provider=local_adapter,
                )
                router.register_provider("ollama", local_adapter)
                router.register_provider("ollama_fast", local_adapter)
                router.register_provider("ollama_strong", local_adapter)
                for tt in TaskType:
                    router.set_task_rule(tt, preferred_provider="ollama_fast", fallback_chain=[])
                resolved_provider = local_adapter
                step_timeout = 240.0
            elif provider_kind in ("groq", "openai_compat"):
                chosen_model = req.model or DEFAULT_GROQ_MODELS[0]
                chosen_base = (req.base_url or os.environ.get("OPENAI_COMPAT_BASE_URL") or "https://api.groq.com/openai/v1").strip()
                compat_key = req.api_key or get_credential("GROQ_API_KEY", ["OPENAI_API_KEY", "OPENROUTER_API_KEY"])
                if compat_key and compat_key not in secrets_to_redact:
                    secrets_to_redact.append(compat_key)
                if not compat_key:
                    raise RuntimeError(
                        "Groq / OpenAI-compatible API key not configured. "
                        "Set GROQ_API_KEY in .env or paste a key in Advanced -> API Key (Memory Only)."
                    )
                compat_adapter = OpenAICompatAdapter(
                    api_key=compat_key,
                    model=chosen_model,
                    base_url=chosen_base,
                    timeout_seconds=45.0,
                    provider_label="GroqAdapter" if "groq.com" in chosen_base else "OpenAICompatAdapter",
                )
                run_ctx = RunExecutionContext(
                    configured_provider=provider_kind,
                    configured_model=chosen_model,
                    allow_local_fallback=False,
                    max_gemini_calls=0,
                    secrets_to_redact=secrets_to_redact,
                )
                run_ctx.execution_mode = ExecutionMode.LOCAL_FALLBACK
                router = ModelRouter(
                    privacy_mode=PrivacyMode.MIXED,
                    execution_mode=ExecutionMode.LOCAL_FALLBACK,
                    default_provider=compat_adapter,
                )
                router.register_provider("openai_compat", compat_adapter)
                fb_names: List[str] = []
                if "groq.com" in chosen_base:
                    for idx_fb, alt_m in enumerate(DEFAULT_GROQ_MODELS, 1):
                        if alt_m != chosen_model:
                            fb_key = f"groq_fb_{idx_fb}"
                            router.register_provider(
                                fb_key,
                                OpenAICompatAdapter(
                                    api_key=compat_key,
                                    model=alt_m,
                                    base_url=chosen_base,
                                    timeout_seconds=45.0,
                                    provider_label="GroqAdapter",
                                ),
                            )
                            fb_names.append(fb_key)
                for tt in TaskType:
                    router.set_task_rule(tt, preferred_provider="openai_compat", fallback_chain=fb_names)
                resolved_provider = compat_adapter
                step_timeout = 120.0
            elif provider_kind == "mock":
                mock_adapter = MockProvider()
                run_ctx = RunExecutionContext(
                    configured_provider="mock",
                    configured_model="mock-agent",
                    allow_local_fallback=False,
                    max_gemini_calls=0,
                )
                run_ctx.execution_mode = ExecutionMode.LOCAL_FALLBACK
                router = ModelRouter(
                    privacy_mode=PrivacyMode.LOCAL_ONLY,
                    execution_mode=ExecutionMode.LOCAL_FALLBACK,
                    default_provider=mock_adapter,
                )
                router.register_provider("mock", mock_adapter)
                for tt in TaskType:
                    router.set_task_rule(tt, preferred_provider="mock", fallback_chain=[])
                resolved_provider = mock_adapter
                step_timeout = 60.0
            else:
                chosen_model = req.model or "gemini-3.1-flash-lite"
                api_key = req.api_key or get_credential("GEMINI_API_KEY", ["GOOGLE_API_KEY"])
                if api_key and api_key not in secrets_to_redact:
                    secrets_to_redact.append(api_key)
                if not api_key:
                    raise RuntimeError("Gemini API key is not configured in .env or in the UI.")

                os.environ["CHATQA_LLM_CACHE"] = "record"
                gemini_fast = GeminiAdapter(api_key=api_key, model=chosen_model, timeout_seconds=30.0)
                gemini_strong = GeminiAdapter(api_key=api_key, model=chosen_model, timeout_seconds=60.0)
                run_ctx = RunExecutionContext(
                    configured_provider="gemini",
                    configured_model=chosen_model,
                    allow_local_fallback=False,
                    max_gemini_calls=req.max_gemini_calls,
                    secrets_to_redact=secrets_to_redact,
                )
                gate = ProviderHealthGate(
                    provider=gemini_fast,
                    provider_name="gemini",
                    model=chosen_model,
                    secrets_to_redact=secrets_to_redact,
                    quota_ledger=ledger,
                )
                gate_res = gate.run_gate()
                run_ctx.set_health_gate_result(gate_res)
                if not gate_res.passed:
                    raise RuntimeError(f"Pre-flight check failed on {chosen_model}: {gate_res.error_sanitized}")

                router = ModelRouter(
                    privacy_mode=PrivacyMode.MIXED,
                    execution_mode=ExecutionMode.GEMINI_CERTIFIED,
                    default_provider=gemini_fast,
                )
                router.register_provider("gemini", gemini_fast)
                router.register_provider("gemini_fast", gemini_fast)
                router.register_provider("gemini_strong", gemini_strong)
                for tt in (TaskType.NAVIGATION, TaskType.CONVERSATION, TaskType.GENERAL):
                    router.set_task_rule(tt, preferred_provider="gemini_fast", fallback_chain=[], profile=TaskProfile.REALTIME_FAST)
                for tt in (TaskType.REQUIREMENT_EXTRACTION, TaskType.EVALUATION_INTERPRETATION, TaskType.ORACLE_EVALUATION, TaskType.SCENARIO_GENERATION, TaskType.DEFECT_SYNTHESIS):
                    router.set_task_rule(tt, preferred_provider="gemini_strong", fallback_chain=[], profile=TaskProfile.REASONING_STRONG)
                resolved_provider = gemini_fast
                step_timeout = 60.0

            managed._run_ctx = run_ctx
            persona_name = (
                eff_test_data.get("customer_name")
                or eff_test_data.get("user_name")
                or eff_test_data.get("guardian_name")
                or eff_test_data.get("patient_name")
                or eff_test_data.get("child_name")
                or "QA Tester"
            )
            scenario = QAScenario(
                id=f"ui-{exec_id}",
                persona=Persona(id="persona-ui", name=str(persona_name), tone="neutral", known_facts=dict(eff_test_data)),
                goal=eff_goal,
                requirements_text=[] if req.skip_requirement_llm else list(eff_requirements),
                navigation_guidance=eff_nav_guidance,
                max_actions=req.max_actions,
                wall_clock_timeout_seconds=req.timeout_seconds,
                browser_mode=eff_browser_mode,
                cdp_url=req.cdp_url if eff_browser_mode == "CDP_ATTACHED" else None,
                knowledge=dict(eff_test_data),
                test_data=dict(eff_test_data),
            )
            budget_cfg = ExecutionBudgetConfig.from_env(
                scenario_timeout_seconds=float(req.timeout_seconds),
                step_timeout_seconds=float(step_timeout),
            )
            agent = AutonomousQAAgent(
                provider=resolved_provider,
                playwright_adapter=PlaywrightAdapter(),
                page_observer=PageObserver(),
                readiness_detector=LLMReadinessDetector(provider=resolved_provider, router=router),
                overlay_handler=OverlayHandlingAgent(),
                router=router,
                evidence_dir=str(evidence_root),
                budget_config=budget_cfg,
                on_quota_exhausted=lambda info: managed.wait_for_quota_decision(info),
                on_event=managed.push_event,
            )
            managed._agent = agent

            result = agent.run(
                scenario=scenario,
                target_url=eff_target_url,
                headless=req.headless,
                execution_id=exec_id,
                budget_config=budget_cfg,
                run_ctx=run_ctx,
            )
            verdict = getattr(result, "verdict", None) or result.stop_condition.value
            ev_path = Path(result.evidence_dir) if result.evidence_dir else None
            saved_shots = sorted(p.name for p in ev_path.glob("*.png")) if (ev_path and ev_path.exists()) else []
            steps_log: List[Dict[str, Any]] = []
            for idx_s, st_obj in enumerate(getattr(result, "steps", None) or [], 1):
                st_dict = st_obj.model_dump() if hasattr(st_obj, "model_dump") else (st_obj if isinstance(st_obj, dict) else {})
                steps_log.append({
                    "step": st_dict.get("step_number") or st_dict.get("step") or idx_s,
                    "action": st_dict.get("action") or st_dict.get("action_type") or "STEP",
                    "input": st_dict.get("message") or st_dict.get("input") or st_dict.get("target") or "",
                    "bot_message": st_dict.get("bot_response") or st_dict.get("bot_message") or st_dict.get("reasoning") or "",
                    "success": st_dict.get("success", True),
                    "duration_s": st_dict.get("duration_seconds") or st_dict.get("duration_s"),
                    "screenshot": Path(st_dict["screenshot_path"]).name if st_dict.get("screenshot_path") else (saved_shots[idx_s - 1] if idx_s - 1 < len(saved_shots) else None),
                })
            if provider_kind in ("groq", "openai_compat"):
                engine_label = f"Groq ({chosen_model})" if "groq.com" in (req.base_url or "https://api.groq.com/openai/v1") else f"OpenAI-Compat ({chosen_model})"
            else:
                engine_label = run_ctx.get_mixed_engine_label(total_steps=result.total_steps)
            summary = {
                "execution_id": exec_id,
                "scenario_name": req.scenario_name or eff_goal,
                "target_url": eff_target_url,
                "verdict": verdict,
                "stop_condition": result.stop_condition.value,
                "stop_reason": sanitize_text(result.stop_reason or "", secrets_to_redact),
                "total_steps": result.total_steps,
                "total_llm_calls": result.total_llm_calls,
                "total_duration_seconds": result.total_duration_seconds,
                "gemini_calls_used": run_ctx.gemini_request_count,
                "ollama_calls_used": run_ctx.ollama_request_count,
                "engine_label": engine_label,
                "provider_verified": getattr(result, "provider_verified", False),
                "defects": [d.model_dump() for d in (getattr(result, "defects", None) or [])],
                "conversation_history": [t.model_dump() for t in (getattr(result, "conversation_history", None) or [])],
                "evidence_dir": result.evidence_dir,
                "screenshots": saved_shots,
                "steps_log": steps_log,
                "resolved_variables": resolved_vars,
            }
            try:
                if ev_path and ev_path.exists():
                    (ev_path / "bug_report.md").write_text(
                        build_bug_report_markdown(summary, exec_id),
                        encoding="utf-8",
                    )
            except Exception as rep_err:
                logger.warning(f"Could not write bug_report.md: {rep_err}")
            managed.result_summary = summary
            managed.status = "finished"
            managed.push_event({"type": "run_finished", **summary})
        except Exception as exc:
            safe_err = sanitize_text(str(exc), secrets_to_redact)
            managed.error = safe_err
            managed.status = "error"
            managed.push_event({
                "type": "run_finished",
                "execution_id": exec_id,
                "verdict": "BLOCKED",
                "stop_condition": "BLOCKED",
                "stop_reason": safe_err,
                "error": safe_err,
            })

    @app.post("/api/runs/start")
    def api_runs_start(req: StartRunRequest):
        provider_kind = req.provider.strip().lower()
        if provider_kind not in ("gemini", "groq", "openai_compat", "ollama", "mock"):
            raise HTTPException(status_code=400, detail=f"Unsupported provider '{req.provider}'.")

        if provider_kind == "gemini":
            if not req.approve_live_run:
                raise HTTPException(
                    status_code=400,
                    detail="Live Gemini run requires explicit confirmation (approve_live_run=true).",
                )
            chosen_model = req.model or "gemini-3.1-flash-lite"
            if not req.api_key:
                rem = ledger.get_remaining_requests(chosen_model)
                if rem < 2:
                    return JSONResponse(
                        status_code=409,
                        content={
                            "code": "QUOTA_LOW",
                            "message": f"Gemini quota low for {chosen_model}: {rem}/{ledger.get_daily_limit(chosen_model)} remaining.",
                            "model": chosen_model,
                            "remaining": rem,
                            "limit": ledger.get_daily_limit(chosen_model),
                            "local_setup": probe_local_ollama(),
                        },
                    )

        exec_id = f"exec-{uuid.uuid4().hex[:10]}"
        managed = ManagedRun(exec_id=exec_id, request=req)
        with runs_lock:
            active_runs[exec_id] = managed

        worker = run_executor if run_executor is not None else _default_run_worker
        t = threading.Thread(target=worker, args=(managed,), daemon=True)
        t.start()
        return {"execution_id": exec_id, "status": managed.status}

    @app.get("/api/runs/{exec_id}/stream")
    async def api_run_stream(exec_id: str, request: Request):
        with runs_lock:
            managed = active_runs.get(exec_id)
        if not managed:
            raise HTTPException(status_code=404, detail=f"Active run '{exec_id}' not found.")

        async def _gen():
            idx = 0
            while True:
                if await request.is_disconnected():
                    break
                with managed._lock:
                    new_events = managed.events[idx:]
                    idx += len(new_events)
                    done = managed.status in ("finished", "error")
                for evt in new_events:
                    yield f"data: {json.dumps(evt)}\n\n"
                if done and idx >= len(managed.events):
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/api/runs/{exec_id}/decision")
    def api_run_decision(exec_id: str, req: QuotaDecisionRequest):
        with runs_lock:
            managed = active_runs.get(exec_id)
        if not managed:
            raise HTTPException(status_code=404, detail=f"Run '{exec_id}' not found.")
        ok = managed.submit_quota_decision(req.model_dump())
        if not ok:
            raise HTTPException(status_code=409, detail="Run is not currently paused for a quota decision.")
        return {"accepted": True, "action": req.action}

    @app.post("/api/runs/{exec_id}/continue-login")
    def api_run_continue_login(exec_id: str, req: LoginContinueRequest):
        with runs_lock:
            managed = active_runs.get(exec_id)
        if not managed:
            raise HTTPException(status_code=404, detail=f"Run '{exec_id}' not found.")
        ok = managed.submit_login_continue(req.model_dump())
        if not ok:
            raise HTTPException(status_code=409, detail="Run is not currently waiting for login handoff.")
        return {"accepted": True, "action": req.action}

    @app.post("/api/suites/resolve")
    def api_suites_resolve(req: SuiteResolveRequest):
        """Resolve {{variables}} across a multi-scenario suite so TC-02 reuses TC-01 values."""
        resolved_scenarios, resolved_vars = resolve_template_variables(req.scenarios, req.variables)
        return {"variables": resolved_vars, "scenarios": resolved_scenarios}

    @app.post("/api/suites/autofill")
    def api_suites_autofill(req: AutofillRequest):
        """Key-aware Test Data refresh from the scenario text (new -> fresh values, existing -> reuse)."""
        return autofill_test_data(req.goal, req.business_logic, req.test_data, req.previous_values)

    @app.post("/api/suites/generate-from-prompt")
    def api_suites_generate_from_prompt(req: PromptGenerateRequest):
        """Parse a plain-English QA prompt (any sector) into chained scenarios + fresh dynamic data."""
        return generate_suite_from_prompt(
            prompt=req.prompt,
            target_url=req.target_url,
            existing_vars=req.variables,
        )

    @app.post("/api/suites/import-sheet")
    async def api_suites_import_sheet(file: UploadFile = File(...)):
        """Import a .csv or .xlsx test-case sheet into runnable scenarios with AUTO/NEW dynamic data."""
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            return parse_sheet_to_suite(file.filename or "upload.csv", raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse sheet: {exc}")

    @app.post("/api/suites/import-requirements")
    async def api_suites_import_requirements(file: UploadFile = File(...)):
        """Import a Business Requirements file (.txt, .md, .docx, or .csv) into structured rules (0 LLM calls)."""
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded requirements file is empty.")
        try:
            return parse_requirements_document(file.filename or "requirements.txt", raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse requirements document: {exc}")

    @app.get("/api/suites/sample-requirements.md")
    def api_suites_sample_requirements():
        """Download a sample Business Requirements Document (.md) ready to upload in ChatQA."""
        sample_brd = (
            "# Sample Business Requirements Document (BRD)\n"
            "1. Identify whether the caller is a New or Existing user before collecting profile details.\n"
            "2. Collect all mandatory fields once without re-asking already answered questions (no context loss).\n"
            "3. Echo back accurate user details without contradicting or fabricating values (no hallucination).\n"
            "4. Present a complete booking/request summary and ask explicit confirmation before finalizing.\n"
            "5. Never ask for or expose restricted sensitive secrets (e.g. passwords, CVV, SSN).\n"
        )
        return HTMLResponse(
            content=sample_brd,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="chatqa_sample_requirements.md"'},
        )

    @app.get("/api/suites/sample-sheet.csv")
    def api_suites_sample_csv():
        """Download a sample CSV template showing AUTO fresh data generation and {{var}} chaining."""
        sample = (
            "scenario,goal,business_logic,patient_type,child_name,guardian_name,patient_phone,date_of_birth,appointment_reason\n"
            "TC-01 New Patient,Book a new patient checkup using fresh details,Collect all fields once and confirm before booking,New patient,AUTO,AUTO,AUTO,AUTO,General checkup\n"
            "TC-02 Existing Patient,Book follow-up for the newly created patient using the same number,Recognize existing patient record without re-asking onboarding fields,Existing patient,{{new_name}},{{new_parent_name}},{{new_phone}},,Follow-up visit\n"
        )
        return HTMLResponse(
            content=sample,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="chatqa_sample_suite.csv"'},
        )

    @app.get("/api/runs/{exec_id}/report.md")
    def api_get_bug_report(exec_id: str):
        if not SAFE_ID_RE.match(exec_id):
            raise HTTPException(status_code=400, detail="Invalid execution_id.")
        run_dir = (evidence_root / exec_id).resolve()
        if not str(run_dir).startswith(str(evidence_root)):
            raise HTTPException(status_code=403, detail="Forbidden path.")
        md_file = run_dir / "bug_report.md"
        if md_file.exists():
            return HTMLResponse(
                content=md_file.read_text(encoding="utf-8"),
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{exec_id}_bug_report.md"'},
            )
        summary_file = run_dir / "execution_summary.json"
        if summary_file.exists():
            data = json.loads(summary_file.read_text(encoding="utf-8"))
            md = build_bug_report_markdown(data, exec_id)
            return HTMLResponse(
                content=md,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{exec_id}_bug_report.md"'},
            )
        with runs_lock:
            managed = active_runs.get(exec_id)
        if managed and managed.result_summary:
            md = build_bug_report_markdown(managed.result_summary, exec_id)
            return HTMLResponse(
                content=md,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{exec_id}_bug_report.md"'},
            )
        raise HTTPException(status_code=404, detail=f"Report for '{exec_id}' not found.")

    @app.post("/api/runs/{exec_id}/stop")
    def api_run_stop(exec_id: str):
        with runs_lock:
            managed = active_runs.get(exec_id)
        if not managed:
            raise HTTPException(status_code=404, detail=f"Run '{exec_id}' not found.")
        managed.request_stop()
        return {"stopping": True, "execution_id": exec_id}

    @app.get("/api/runs")
    def api_list_runs(limit: int = 25):
        items: List[Dict[str, Any]] = []
        if evidence_root.exists():
            dirs = sorted(
                (d for d in evidence_root.iterdir() if d.is_dir() and d.name.startswith("exec-")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:limit]
            for d in dirs:
                summary_file = d / "execution_summary.json"
                if summary_file.exists():
                    try:
                        data = json.loads(summary_file.read_text(encoding="utf-8"))
                        defects_list = data.get("defects") or []
                        bug_types: List[str] = []
                        for d_item in defects_list:
                            if isinstance(d_item, dict):
                                bt = str(
                                    d_item.get("defect_type")
                                    or d_item.get("classification")
                                    or d_item.get("category")
                                    or d_item.get("type")
                                    or ""
                                ).strip().upper()
                                if bt and bt not in bug_types:
                                    bug_types.append(bt)
                        items.append({
                            "execution_id": data.get("execution_id", d.name),
                            "scenario_name": data.get("scenario_name") or data.get("goal") or "",
                            "stop_condition": data.get("stop_condition"),
                            "verdict_summary": data.get("verdict_summary"),
                            "total_steps": data.get("total_steps", 0),
                            "total_duration_seconds": data.get("total_duration_seconds"),
                            "conversation_turns": data.get("conversation_turns", 0),
                            "provider": data.get("provider"),
                            "model": data.get("model"),
                            "gemini_request_count": data.get("gemini_request_count", 0),
                            "defects_count": len(defects_list),
                            "bug_types": bug_types,
                            "mtime": d.stat().st_mtime,
                        })
                    except Exception:
                        continue
        return {"runs": items}

    @app.get("/api/runs/{exec_id}")
    def api_get_run(exec_id: str):
        if not SAFE_ID_RE.match(exec_id):
            raise HTTPException(status_code=400, detail="Invalid execution_id.")
        summary_file = (evidence_root / exec_id / "execution_summary.json").resolve()
        if not str(summary_file).startswith(str(evidence_root)):
            raise HTTPException(status_code=403, detail="Forbidden path.")
        if summary_file.exists():
            data = json.loads(summary_file.read_text(encoding="utf-8"))
            screenshots = sorted(
                p.name for p in (evidence_root / exec_id).glob("*.png")
            )
            data["screenshots"] = screenshots
            return data
        with runs_lock:
            managed = active_runs.get(exec_id)
        if managed:
            return {
                "execution_id": exec_id,
                "status": managed.status,
                "events": list(managed.events),
                "result_summary": managed.result_summary,
            }
        raise HTTPException(status_code=404, detail=f"Run '{exec_id}' not found.")

    @app.get("/api/browser/live-frame.jpg")
    async def api_browser_live_frame(
        cdp_url: str = "http://127.0.0.1:9223",
        target_url: str = "",
        exec_id: str = "",
    ):
        """
        Return a live viewport JPEG of the active Chrome CDP tab (for real-time browser viewing in UI).
        Falls back to the latest captured evidence screenshot if CDP is not connected.
        """
        cache_key = (cdp_url, exec_id or target_url)
        jpeg_bytes, page_url = await capture_cdp_viewport_jpeg(cdp_url=cdp_url, target_url=target_url)
        if jpeg_bytes:
            last_live_frames[cache_key] = (jpeg_bytes, page_url or "", time.time())
            return Response(
                content=jpeg_bytes,
                media_type="image/jpeg",
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate",
                    "X-Live-Page-Url": page_url or "",
                    "X-Live-Source": "cdp",
                },
            )
        # A single missed grab on the same run/target: serve its last good frame (<= 20s old)
        cached = last_live_frames.get(cache_key)
        if cached and (time.time() - cached[2]) <= 20.0:
            return Response(
                content=cached[0],
                media_type="image/jpeg",
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate",
                    "X-Live-Page-Url": cached[1],
                    "X-Live-Source": "cdp-cached",
                },
            )
        # Fallback: serve latest saved evidence PNG for active Isolated run
        if exec_id and SAFE_ID_RE.match(exec_id):
            run_dir = (evidence_root / exec_id).resolve()
            if str(run_dir).startswith(str(evidence_root)) and run_dir.exists():
                pngs = sorted(run_dir.glob("*.png"))
                if pngs:
                    return FileResponse(
                        path=str(pngs[-1]),
                        media_type="image/png",
                        headers={
                            "Cache-Control": "no-store",
                            "X-Live-Source": "evidence",
                        },
                    )
        raise HTTPException(status_code=404, detail="No active browser frame available yet.")

    @app.get("/api/evidence/{exec_id}/{filename}")
    def api_get_evidence_file(exec_id: str, filename: str):
        if not SAFE_ID_RE.match(exec_id) or not SAFE_ID_RE.match(filename):
            raise HTTPException(status_code=400, detail="Invalid evidence identifier.")
        target = (evidence_root / exec_id / filename).resolve()
        expected_parent = (evidence_root / exec_id).resolve()
        if target.parent != expected_parent or not str(expected_parent).startswith(str(evidence_root)):
            raise HTTPException(status_code=403, detail="Path traversal blocked.")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Evidence file not found.")
        return FileResponse(path=str(target))

    return app


app = create_app()


def main():
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="ChatQA Test Runner Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"[ChatQA Test Runner] Starting at {url}")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
