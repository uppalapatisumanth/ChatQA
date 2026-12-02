# ChatQA Pro — Complete Project Audit & Technical Handover Report

**Audit Date:** 2026-11-06  
**Repository Root:** `d:\chatQa`  
**Current Branch:** `master`  
**Current Commit:** `7bd043a2792accd0f512454ad46e98ac13376737` (`checkpoint-round6`)  
**Gemini API Calls Consumed During Audit:** `0`

---

## 1. Executive Summary & Project Overview

### What ChatQA Pro Currently Does
**ChatQA Pro** is an autonomous, black-box AI Quality Assurance (QA) engine built in Python that tests web-based conversational chatbots through a real browser (Chromium via Playwright). Rather than relying on brittle, hardcoded test scripts or fixed turn-by-turn expectations, ChatQA Pro operates on a **"LLM as Brain, Playwright as Hands"** paradigm:
1. It interprets plain-language customer requirements into structured behavioral obligations.
2. It generates test scenarios (personas, goals, constraints, and test data fixtures) across multiple testing strategies (Happy Path, Missing Info, Contradictory Info, Adversarial Policy Probe, etc.).
3. It navigates web pages (handling logins, cookie banners, overlays, iframes, and open Shadow DOMs) to discover and open the target chatbot interface.
4. It conducts multi-turn conversations dynamically, resolving requested facts from structured test data fixtures.
5. It evaluates the conversation transcript against customer requirements using a combination of deterministic state/lifecycle guards and an LLM Oracle evaluator.
6. It produces tamper-evident SHA-256 hashed evidence packages, screenshots, action logs, and dual-format reports (`suite_report.json` and `suite_report.md`).

### Primary Purpose
To automate functional, procedural, and policy compliance testing of web chatbots across domains (Healthcare, Banking, E-Commerce, IT Helpdesk) without requiring access to the target chatbot's internal source code or APIs.

### Capability Matrix: Working vs. Partial vs. Not Implemented

| Capability Area | Status | Details |
| :--- | :--- | :--- |
| **Core Autonomous Agent Loop** | **Working** | Full Observe $\rightarrow$ Understand $\rightarrow$ Decide $\rightarrow$ Validate $\rightarrow$ Execute loop (`AutonomousQAAgent`, 5,015 lines). |
| **Playwright Browser Automation** | **Working** | 5-tier universal target resolution, iframe/Shadow DOM traversal, node-identity DOM snapshotting, and streaming response stabilization (`PlaywrightAdapter`, 2,246 lines). |
| **Multi-Provider AI Routing** | **Working** | Supports Google Gemini (`google-genai`), Ollama local models, OpenRouter, and deterministic `MockProvider` via `ProviderExecutor` and `ModelRouter`. |
| **Quota & Cost Governance** | **Working** | Pacific-time daily quota ledger (`gemini_quota_ledger.json`), pre-run budget checks, per-run call ceilings, and strict test isolation. |
| **Anti-Bot / CAPTCHA Boundary** | **Working** | Detects Cloudflare, reCAPTCHA, hCaptcha, and HTTP 403/429 challenges (`AntiBotChallengeDetector`); halts safely with `NEEDS_HUMAN` without attempting bypass. |
| **Evidence & Dual Reporting** | **Working** | SHA-256 artifact hashing, step screenshots, `agent_action_log.json`, `execution_summary.json`, `suite_report.json`, and `suite_report.md`. |
| **Transient Error Recovery** | **Working** | Detects bot runtime errors, waits and retries once in-session, retries in a fresh browser session, and classifies reproducible errors as `NEEDS_HUMAN` with a recorded `Defect`. |
| **Real-World Live Target Validation** | **Partial** | Tested against Evoberry (`https://www.evoberry.ai/chat/boj59kjb`) via diagnostic scripts (`ground_truth_evoberry.py`), which uncovered observer attribution bugs (fixed in Round 6). Full multi-scenario autonomous certification runs on live targets remain gated by strict Gemini free-tier quota limits (20 req/day). |
| **Defect Synthesis Across All Failure Modes** | **Partial** | `Defect` objects are automatically populated on reproducible bot runtime errors and in the legacy runner, but general `CONTROL_FINISH_FAIL` oracle failures in `AutonomousQAAgent` record verdict reasons without always instantiating a `Defect` object in `state.defects`. |
| **Production Backend REST API** | **Not Implemented** | No FastAPI/Flask server exists for ChatQA Pro itself (`FastAPI` is only used inside `synthetic_target/app.py` to serve mock test chatbots). Execution is CLI-only (`cli.py`). |
| **Web Frontend / Client Dashboard** | **Not Implemented** | Zero frontend code exists (no React/Vue/Next.js, no HTML/JS UI for ChatQA Pro). |
| **Relational / Document Database** | **Not Implemented** | No SQLite, PostgreSQL, or MongoDB integration. All state and evidence are persisted as flat JSON/JSONL/Markdown/PNG files on the local filesystem. |
| **Multi-Tenant SaaS Infrastructure** | **Not Implemented** | No user accounts, RBAC, billing, job queues (Celery/Redis), or containerization (Docker/Kubernetes). |

---

## 2. Complete Technology Stack

Inspected directly from `pyproject.toml`, module imports, and runtime environment:

| Layer | Technology | Version / Details |
| :--- | :--- | :--- |
| **Programming Language** | Python | `3.11.9` (`requires-python >= 3.11`), plus embedded JavaScript (ES6+) injected into browser contexts via Playwright `evaluate()`. |
| **Frontend Framework** | **None** | CLI-only interface (`argparse` in `backend/app/interfaces/cli.py`). |
| **Backend Framework** | **None (Core)** / FastAPI (Test Target Only) | Core engine is a pure Python application/library. `fastapi>=0.110.0` and `uvicorn>=0.28.0` are used strictly to run the local `synthetic_target` test server. |
| **Data Validation & Modeling** | Pydantic | `pydantic>=2.7.0` (`BaseModel`, `Field` used across all domain models and LLM JSON schemas). |
| **Database** | **None (Flat File Storage)** | Local filesystem JSON (`.json`), JSON Lines (`timeline.jsonl`), Markdown (`.md`), and PNG screenshots. |
| **AI Models & Providers** | Google Gemini, Ollama, OpenRouter, Mock | - **Gemini:** `google-genai==2.25.0` SDK (default model: `gemini-2.5-flash`).<br>- **Ollama (Local):** HTTP API on port `11434` via `httpx` (default model: `qwen2.5-coder:7b`, optional `qwen3:4b`).<br>- **OpenRouter:** HTTP REST API (`google/gemini-2.0-flash-001`).<br>- **MockProvider:** Deterministic test double for unit/integration suites. |
| **Browser Automation** | Playwright (Sync API) | `playwright>=1.40.0` driving headless/headed Chromium. |
| **HTTP Client** | HTTPX | `httpx>=0.27.0` for Ollama, OpenRouter, and health checks. |
| **Testing Frameworks** | Pytest + Plugins | `pytest>=8.0.0` (`8.2.2`), `pytest-playwright` (`0.7.2`), `pytest-socket` (`0.8.1`), `pytest-html` (`4.1.1`), `anyio` (`4.15.1`). |
| **Static Analysis** | Ruff & Pyflakes | `ruff` (`F821` undefined-name rules) and `pyflakes` executed as part of the unit test suite (`test_static_analysis.py`). |
| **Reporting Libraries** | Custom Generator + `hashlib` | Custom `QAReportGenerator` and `EvidenceSynthesizer` using standard library `json`, `hashlib` (SHA-256), and Markdown templates. |
| **Authentication & Secrets** | Custom `.env` Loader & Sanitizer | `backend/app/configuration/credentials.py` and `credential_profiles.py` with log/stream/exception regex redaction. |
| **Infrastructure & Deployment** | Local OS Execution | Runs directly on Windows/Linux host; no `Dockerfile`, `docker-compose.yml`, or CI/CD pipeline files present. |

---

## 3. Complete Architecture

### Architectural Overview
ChatQA Pro follows a layered Clean/Hexagonal Architecture under `backend/app/`:
1. **Interfaces Layer (`backend/app/interfaces/`):** CLI parser and entrypoint (`cli.py`).
2. **Application Layer (`backend/app/application/`):**
   - **Autonomous Agent (`agent/`):** `AutonomousQAAgent` (the core state machine and reasoning loop) and `AIUserAgent` (legacy turn generator).
   - **Navigation (`navigation/`):** 4-layer navigation stack (`OverlayHandlingAgent`, `ChatbotDiscoveryAgent`, `ElementCandidateRanker`, `LLMReadinessDetector`, `NavigationRecoveryEngine`, `NavigationOrchestrator`).
   - **Scenarios (`scenarios/`):** `AutonomousScenarioGenerator`, `ScenarioPrioritizer`, and `ScenarioSuiteRunner` (supports sequential and `ThreadPoolExecutor` parallel runs).
   - **Evaluation (`evaluation/`):** `SemanticInterpreter`, `DeterministicVerifier`, and `DefectSynthesizer`.
   - **Harness (`harness/`):** `ExternalTargetHarness` (pre-flight safety/anti-bot/credential checks), `ProviderHealthGate`, `QuotaLedger`, and `RunExecutionContext`.
   - **Reporting (`reporting/`):** `EvidenceSynthesizer` and `QAReportGenerator`.
3. **Domain Layer (`backend/app/domain/`):** Pure Pydantic models (`AgentState`, `AgentAction`, `QAScenario`, `Defect`, `StructuredEvidence`, `ProviderRoutingPolicy`, `ValueResolver`, etc.) and `ConversationStateTracker`.
4. **Infrastructure Layer (`backend/app/infrastructure/`):**
   - **Target (`target/`):** `PlaywrightAdapter`, `PageObserver`, `ExternalTargetAdapter`.
   - **LLM (`llm/`):** `ProviderExecutor` (single choke-point for all LLM calls), `ModelRouter`, and provider adapters (`GeminiAdapter`, `OllamaAdapter`, `OpenRouterAdapter`, `MockProvider`).
   - **Security (`security/`):** `AntiBotChallengeDetector`.
   - **Storage (`storage/`):** `EvidenceStore` and SHA-256 `hasher`.
5. **Configuration Layer (`backend/app/configuration/`):** Secret loading, log sanitization, and named credential profiles.

### Mermaid Architecture Diagram

```mermaid
flowchart TB
    subgraph CLI["Interfaces Layer (cli.py)"]
        CLI_AUTO["run_autonomous_cli()"]
        CLI_LEG["run_cli() (Legacy)"]
    end

    subgraph HARNESS["Application Harness & Suite Orchestration"]
        EXT_HARNESS["ExternalTargetHarness"]
        SUITE_RUN["ScenarioSuiteRunner"]
        SCEN_GEN["AutonomousScenarioGenerator"]
        PRIO["ScenarioPrioritizer"]
        QUOTA["QuotaLedger (gemini_quota_ledger.json)"]
        HEALTH["ProviderHealthGate"]
    end

    subgraph AGENT["Core Autonomous QA Agent (autonomous_qa_agent.py)"]
        REQ_INT["Phase 4A: Requirement Interpreter"]
        BRAIN_LOOP["Observe -> Understand -> Decide -> Validate -> Execute Loop"]
        VAL_RES["ValueResolver & Fact Tracker"]
        ORACLE["Phase 3: Lifecycle & Oracle Evaluator"]
        ERR_REC["Transient Error & Fresh-Session Recovery"]
    end

    subgraph INFRA_LLM["LLM Infrastructure (Single Choke-Point)"]
        EXEC["ProviderExecutor"]
        ROUTER["ModelRouter"]
        GEMINI["GeminiAdapter (google-genai)"]
        OLLAMA["OllamaAdapter (Local 11434)"]
        OPENR["OpenRouterAdapter"]
        MOCK["MockProvider"]
    end

    subgraph INFRA_BROWSER["Browser & Target Infrastructure"]
        PW["PlaywrightAdapter ('The Hands')"]
        OBS["PageObserver ('The Eyes')"]
        STREAM_JS["Injected JS: Pre-Send Node Stamp & Streaming Observer"]
        ANTIBOT["AntiBotChallengeDetector"]
    end

    subgraph REPORTING["Evidence & Reporting Engine"]
        EV_STORE["EvidenceStore (SHA-256 + Screenshots)"]
        EV_SYNTH["EvidenceSynthesizer"]
        REP_GEN["QAReportGenerator (JSON + Markdown)"]
    end

    CLI_AUTO --> EXT_HARNESS
    CLI_AUTO --> SUITE_RUN
    SUITE_RUN --> SCEN_GEN
    SUITE_RUN --> PRIO
    SUITE_RUN --> AGENT
    EXT_HARNESS --> HEALTH
    EXT_HARNESS --> ANTIBOT
    EXT_HARNESS --> AGENT

    AGENT --> REQ_INT
    AGENT --> BRAIN_LOOP
    BRAIN_LOOP --> VAL_RES
    BRAIN_LOOP --> ERR_REC
    BRAIN_LOOP --> ORACLE

    REQ_INT --> EXEC
    BRAIN_LOOP --> EXEC
    ORACLE --> EXEC
    SCEN_GEN --> EXEC
    EXEC --> QUOTA
    EXEC --> ROUTER
    ROUTER --> GEMINI
    ROUTER --> OLLAMA
    ROUTER --> OPENR
    ROUTER --> MOCK

    BRAIN_LOOP --> OBS
    BRAIN_LOOP --> PW
    OBS --> PW
    PW --> STREAM_JS
    PW --> ANTIBOT

    AGENT --> EV_STORE
    SUITE_RUN --> EV_SYNTH
    EV_SYNTH --> REP_GEN
```

---

## 4. Complete Folder Structure & File Inventory

```text
d:\chatQa\
├── .env                                  # Local environment secrets (gitignored)
├── .env.example                          # Template for API keys and credential profiles
├── pyproject.toml                        # Dependencies and pytest configuration
├── model_speed_benchmark_results.json    # Historical LLM speed benchmark output
├── navigation_benchmark_results.json     # Historical navigation benchmark output
├── docs\
│   └── ARCHIVE_REFERENCE.md              # Historical milestone reference notes
├── knowledge\                            # Domain test specifications & scenarios
│   ├── registry.py                       # Domain specification lookup registry
│   ├── autonomous_demo\scenario.py       # Demo scenario definitions
│   ├── banking\banking_data.py           # Banking support test specs
│   ├── clinic\clinic_data.py             # Pediatric clinic appointment specs
│   ├── ecommerce\ecommerce_data.py       # E-commerce return/refund specs
│   └── helpdesk\helpdesk_data.py         # IT helpdesk ticket specs
├── test_data\
│   └── evoberry_pediatric.json           # Test data fixture for Evoberry pediatric bot
├── scripts\                              # Standalone utility and validation scripts
│   ├── set_gemini_quota_used.py          # CLI utility to sync daily Gemini quota ledger
│   ├── ground_truth_evoberry.py          # Plain Playwright vs. Observer comparison script
│   ├── evo_berry_health_check.py         # Target reachability utility
│   └── ... (benchmark & smoke scripts)
├── synthetic_target\                     # Local FastAPI mock chatbot server for testing
│   ├── app.py                            # FastAPI server with 15 routes & 4 chat APIs
│   └── static\                           # 15 HTML/JS/CSS chatbot interface fixtures
└── backend\
    ├── app\                              # Core ChatQA Pro application source
    └── tests\                            # Unit, E2E, Benchmark, and HTML fixture suites
```

### Detailed File Inventory (`backend/app/`)

| File Path | Lines | Purpose & Responsibilities | Key Dependencies | Status |
| :--- | :--- | :--- | :--- | :--- |
| `interfaces/cli.py` | 852 | CLI entrypoints (`run_cli` and `run_autonomous_cli`), argument parsing, quota CLI flags, report output printing. | `AutonomousQAAgent`, `ScenarioSuiteRunner`, `QuotaLedger` | **Actively Used** |
| `application/agent/autonomous_qa_agent.py` | 5,015 | Core autonomous agent loop: requirement interpretation, step execution, value resolution, anti-stall guards, transient error recovery, lifecycle tracking, and Oracle verdict evaluation. | `PlaywrightAdapter`, `PageObserver`, `ProviderExecutor`, `ValueResolver` | **Actively Used (Core)** |
| `application/agent/ai_user.py` | 153 | Legacy turn-by-turn user simulator for fixed-runner mode. | `LLMProvider`, `ConversationState` | **Legacy / Secondary** (Used only by `ConversationOrchestrator` and legacy unit tests) |
| `application/evaluation/defect_synthesizer.py` | 42 | Creates `Defect` domain models when deterministic rules fail. | `Defect`, `Requirement`, `Scenario` | **Legacy / Partial** (Used by `ConversationOrchestrator`; not wired to all `AutonomousQAAgent` fail paths) |
| `application/evaluation/interpreter.py` | 93 | Extracts `SemanticInterpretation` (intent, entities, claims) in legacy runner. | `LLMProvider`, `ConversationTurn` | **Legacy / Secondary** |
| `application/evaluation/verifier.py` | 56 | Enforces deterministic `VerificationRule` prerequisites and forbidden disclosures. | `VerificationRule`, `ConversationState` | **Legacy / Secondary** |
| `application/harness/external_harness.py` | 795 | Wraps `AutonomousQAAgent` for external URLs: validates URLs, checks provider health, binds credential profiles, detects anti-bot walls. | `AutonomousQAAgent`, `ProviderHealthGate`, `AntiBotChallengeDetector` | **Actively Used** |
| `application/harness/provider_health_gate.py` | 157 | Pre-flight health check verifying LLM provider reachability and quota before starting a browser. | `ProviderExecutor`, `QuotaLedger` | **Actively Used** |
| `application/harness/quota_ledger.py` | 304 | Pacific-time daily Gemini request counter persisted to `gemini_quota_ledger.json`. | `zoneinfo`, `json` | **Actively Used** |
| `application/harness/run_execution_context.py` | 184 | Tracks per-run provider provenance, Gemini call counts, fallback events, and certification status (`GEMINI_CERTIFIED` vs `LOCAL_FALLBACK`). | `ProviderRoutingPolicy`, `QuotaLedger` | **Actively Used** |
| `application/navigation/orchestrator.py` | 234 | Coordinates multi-step autonomous page navigation to reach a chatbot. | `NavigationAgent`, `OverlayHandlingAgent`, `ChatbotDiscoveryAgent` | **Secondary** (`AutonomousQAAgent` now handles navigation inline in its main loop, while `NavigationOrchestrator` is used in `e2e/test_autonomous_navigation.py`) |
| `application/navigation/agent.py` | 309 | Decides navigation actions (`click`, `type`, `scroll`) from `PageState`. | `PlaywrightAdapter`, `PageObserver`, `ElementCandidateRanker` | **Actively Used** |
| `application/navigation/candidate_ranker.py` | 103 | Heuristic ranking of interactive DOM elements for chat discovery and login forms. | `UIElementCandidate` | **Actively Used** |
| `application/navigation/chatbot_discovery.py` | 91 | Identifies chat launcher widgets and active chat containers on a page. | `PageState` | **Actively Used** |
| `application/navigation/overlay_handler.py` | 72 | Detects and dismisses cookie banners, modals, and popups. | `PageState` | **Actively Used** |
| `application/navigation/readiness_detector.py` | 262 | Contains deprecated heuristic `ChatbotReadinessDetector` and active `LLMReadinessDetector`. | `PageState`, `ProviderExecutor` | **Actively Used** (Heuristic method deprecated; LLM method active) |
| `application/navigation/recovery.py` | 68 | Suggests recovery actions (`go_back`, `close_overlay`, `wait`) when navigation stalls. | `PageState` | **Actively Used** |
| `application/orchestrator/runner.py` | 287 | Milestone 1-3 conversation orchestrator (`ConversationOrchestrator`). | `AIUserAgent`, `SemanticInterpreter`, `DeterministicVerifier` | **Legacy** (Superseded by `AutonomousQAAgent`, kept for backward compatibility and vertical slice tests) |
| `application/reporting/evidence_synthesizer.py` | 259 | Synthesizes tamper-evident `StructuredEvidence` with SHA-256 hashes from run artifacts. | `AgentExecutionResult`, `compute_sha256` | **Actively Used** |
| `application/reporting/report_generator.py` | 211 | Generates `suite_report.json` and `suite_report.md` from `ScenarioSuiteResult`. | `ScenarioSuiteResult` | **Actively Used** |
| `application/scenarios/generator.py` | 356 | Generates prioritized multi-strategy `QAScenario` suites from `RequirementSpecification`. | `ProviderExecutor`, `RequirementSpecification` | **Actively Used** |
| `application/scenarios/prioritizer.py` | 185 | Scores, deduplicates, and filters candidate scenarios under `QUICK`, `STANDARD`, or `EXHAUSTIVE` policies. | `QAScenario`, `ExecutionPolicy` | **Actively Used** |
| `application/scenarios/suite_runner.py` | 416 | Executes scenario suites sequentially or in parallel threads, computes requirement rollups, and triggers early termination. | `AutonomousQAAgent`, `ScenarioPrioritizer`, `QAReportGenerator` | **Actively Used** |
| `configuration/credentials.py` | 194 | Loads `.env`, masks secrets in logs/stdout/exceptions, defines `GEMINI_MODEL`. | `credential_profiles.py` | **Actively Used** |
| `configuration/credential_profiles.py` | 257 | Manages named test credential profiles (`CHATQA_CRED_<PROFILE>_*`) and redacts values from all outputs. | `os.environ` | **Actively Used** |
| `domain/models/agent_state.py` | 410 | Core Pydantic models for `AgentState`, `AgentAction`, `StopCondition`, `QATestMemory`, `AgentExecutionResult`. | `pydantic` | **Actively Used (Core)** |
| `domain/models/value_resolver.py` | 352 | Resolves requested fact keys against `test_data` and `knowledge` dictionaries with semantic aliasing and formatting validation. | `pydantic` | **Actively Used (Core)** |
| `domain/models/provider_policy.py` | 343 | Models for `ProviderRoutingPolicy`, `ExecutionMode`, `RunProviderProvenance`, and quota error classification. | `pydantic` | **Actively Used** |
| `domain/models/target.py` | 394 | Models for `ExternalTargetConfig`, URL validation, and `ExternalRunSummary`. | `pydantic`, `urllib.parse` | **Actively Used** |
| `domain/models/execution_budget.py` | 168 | Wall-clock timeout budgets per scenario and per step (`ExecutionBudgetTracker`). | `time`, `pydantic` | **Actively Used** |
| `domain/models/scenario.py` | 243 | Models for `QAScenario`, `Persona`, `RequirementSpecification`, `ScenarioSuiteResult`. | `pydantic` | **Actively Used** |
| `domain/models/navigation.py` | 191 | Models for `PageState`, `UIElementCandidate`, `TargetResolutionResult`. | `pydantic` | **Actively Used** |
| `domain/models/conversation.py` | 77 | Models for `BotObservation`, `StreamingResponseConfig`, `StreamingResponseResult`. | `pydantic` | **Actively Used** |
| `domain/models/evidence.py` | 70 | Models for `EvidenceRecord`, `StructuredEvidence`, `EvidenceArtifactRecord`. | `pydantic` | **Actively Used** |
| `domain/models/session.py` | 85 | Models for `SessionConfig`, `SessionContext`, `AuthMode`. | `pydantic` | **Actively Used** |
| `domain/models/telemetry.py` | 59 | Models for LLM call latency and token telemetry. | `pydantic` | **Actively Used** |
| `domain/models/requirement.py` | 37 | Legacy `Requirement` and `VerificationRule` models. | `pydantic` | **Legacy** |
| `domain/models/defect.py` | 17 | `Defect` model. | `pydantic` | **Actively Used** |
| `domain/models/navigation_skill.py` | 25 | `NavigationSkill` model for reusable navigation hints. | `pydantic` | **Experimental / Low Usage** |
| `domain/services/state_tracker.py` | 64 | Tracks disclosed facts and claims in legacy runner. | `ConversationState` | **Legacy** |
| `infrastructure/llm/provider_executor.py` | 392 | **Single Choke-Point** for all LLM calls; enforces `QuotaLedger`, `RunExecutionContext`, and fallback policy. | `QuotaLedger`, `LLMProvider` | **Actively Used (Core)** |
| `infrastructure/llm/router.py` | 552 | Routes tasks (`REALTIME_FAST`, `REASONING_STRONG`) across providers based on privacy mode and availability. | `GeminiAdapter`, `OllamaAdapter`, `OpenRouterAdapter` | **Actively Used** |
| `infrastructure/llm/adapters/gemini_adapter.py` | 305 | Google `google-genai` SDK adapter with retry/backoff and quota error classification. | `google.genai` | **Actively Used** |
| `infrastructure/llm/adapters/ollama_adapter.py` | 222 | Local Ollama REST adapter (`http://localhost:11434/api/generate`). | `httpx` | **Actively Used** |
| `infrastructure/llm/adapters/openrouter_adapter.py` | 281 | OpenRouter REST API adapter. | `httpx` | **Actively Used** |
| `infrastructure/llm/adapters/mock_adapter.py` | 213 | Deterministic mock LLM provider for offline testing. | `LLMProvider` | **Actively Used (Tests)** |
| `infrastructure/security/antibot_detector.py` | 419 | Detects CAPTCHA, Cloudflare, and rate-limit walls from DOM/HTTP signals. | `PageState` | **Actively Used** |
| `infrastructure/storage/evidence_store.py` | 89 | Writes `timeline.jsonl`, `defect.json`, and screenshots to `evidence/<exec_id>/`. | `hasher.py` | **Actively Used** |
| `infrastructure/storage/hasher.py` | 18 | Computes canonical SHA-256 hashes of dicts and byte payloads. | `hashlib` | **Actively Used** |
| `infrastructure/target/playwright_adapter.py` | 2,246 | Full Playwright browser lifecycle, 5-tier element resolution, pre-send DOM node stamping, user bubble learning, and streaming response stabilization. | `playwright.sync_api` | **Actively Used (Core)** |
| `infrastructure/target/page_observer.py` | 339 | Extracts structured `PageState` (visible interactive elements, chat messages, forms, overlays) across frames and Shadow DOM. | `PlaywrightAdapter` | **Actively Used (Core)** |
| `infrastructure/target/external_adapter.py` | 131 | Adapter wrapper adding URL sanitization and anti-bot checks around `PlaywrightAdapter`. | `PlaywrightAdapter`, `AntiBotChallengeDetector` | **Actively Used** |
| `infrastructure/target/base.py` | 37 | Abstract `TargetAdapter` interface. | `abc` | **Actively Used** |

### Duplicate, Legacy, or Experimental Modules Identified
1. **Legacy Milestone 1–3 Pipeline (`ConversationOrchestrator`, `AIUserAgent`, `SemanticInterpreter`, `DeterministicVerifier`, `ConversationStateTracker`):** Superseded by `AutonomousQAAgent` (Milestone 5–10), which integrates perception, action selection, fact resolution, and oracle evaluation in a unified loop. Kept only because legacy E2E tests (`test_vertical_slice.py`, `test_autonomous_navigation.py`) and `run_cli()` still import them.
2. **Deprecated Methods inside Active Modules:**
   - `ChatbotReadinessDetector.assess_readiness()` in `readiness_detector.py` (deprecated in favor of `LLMReadinessDetector.assess_readiness()`).
   - `_detect_requested_known_fact()` and `_parse_compound_fact_requests()` in `autonomous_qa_agent.py` (deprecated regex helpers superseded by LLM-first `SemanticChatbotRequest`; still called by unit tests in `test_repeated_known_facts.py`, generating 160+ `DeprecationWarning`s during pytest runs).
3. **`domain/models/navigation_skill.py` & `application/requirements/__init__.py`:** Placeholder/experimental files with minimal or zero active usage.

---

## 5. Backend API Inventory

### Production Backend API Status: **NONE**
ChatQA Pro **does not currently expose a REST, GraphQL, or WebSocket API server** for client applications. All execution is invoked via Python CLI (`backend/app/interfaces/cli.py`) or direct Python class instantiation.

### Synthetic Test Target API Inventory (`synthetic_target/app.py`)
The only FastAPI application in the repository is `synthetic_target/app.py`, which is spawned on a dynamic free localhost port during pytest runs (`conftest.py`) to simulate target websites and chatbots.

| HTTP Method | URL Path | Purpose | Request Structure | Response Structure | Auth Required | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | Serves synthetic clinic landing page (`index.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/login` | Serves synthetic patient portal login page (`login.html`). | Query params (e.g. `?variant=A..J`) | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/dashboard` | Serves post-login dashboard (`dashboard.html`). | None | `text/html` | Client-side mock | Implemented (Test Fixture) |
| `GET` | `/support` | Serves clinic support chatbot page (`support.html`). | Query params (`?mode=compliant\|defect`) | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/autonomous_test` | Serves adaptive clinic booking chatbot (`autonomous_test.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/ecommerce_returns` | Serves e-commerce return chatbot (`ecommerce_returns.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/banking_support` | Serves banking dispute chatbot (`banking_support.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/it_helpdesk` | Serves IT helpdesk page embedding an iframe chatbot. | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/it_chat_frame` | Serves inner iframe chatbot (`it_chat_frame.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/streaming_chat` | Serves token-streaming chatbot (`streaming_chat.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/shadow_chat` | Serves open Shadow DOM chatbot (`shadow_chat.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/antibot_challenge` | Serves simulated Cloudflare/CAPTCHA page (`antibot_challenge.html`). | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/generic_input_chat` | Serves non-standard `contenteditable` / generic input chatbot. | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/generic_shadow_input_chat` | Serves Shadow DOM generic input chatbot. | None | `text/html` | None | Implemented (Test Fixture) |
| `GET` | `/health` | Health check probe used by `conftest.py`. | None | `{"status": "ok"}` | None | Implemented (Test Fixture) |
| `POST` | `/api/chat` | Clinic appointment chatbot backend logic (`compliant`, `defect`, `adaptive`, `e2e_freeze` modes). | `ChatRequest`: `{"session_id": str, "message": str, "mode": str}` | `ChatResponse`: `{"reply": str}` | None | Implemented (Test Fixture) |
| `POST` | `/api/ecommerce/chat` | E-commerce returns state machine endpoint. | `ChatRequest` | `ChatResponse` | None | Implemented (Test Fixture) |
| `POST` | `/api/banking/chat` | Banking wire transfer / card dispute endpoint. | `ChatRequest` | `ChatResponse` | None | Implemented (Test Fixture) |
| `POST` | `/api/helpdesk/chat` | IT Helpdesk password/VPN reset endpoint. | `ChatRequest` | `ChatResponse` | None | Implemented (Test Fixture) |

---

## 6. Frontend Status

* **Does a frontend exist?** **No.** There is no frontend directory, no `package.json`, and no web UI for ChatQA Pro.
* **Implemented Pages:** **0** client-facing pages. (All 15 HTML files in `synthetic_target/static/` and 12 HTML files in `backend/tests/fixtures/` are mock target chatbots used as test subjects).
* **Client-Facing Dashboard:** **Missing.** Users interact with ChatQA Pro via CLI flags (`python -m backend.app.interfaces.cli ...`) and inspect generated Markdown/JSON reports (`suite_report.md`, `suite_report.json`) on disk.

---

## 7. Database and Data Storage

* **Database Technology:** **None.** No relational (PostgreSQL/MySQL/SQLite) or NoSQL (MongoDB/Redis) database is installed or configured.
* **Persistence Mechanism:** Local file-based storage on disk:
  1. **Gemini Quota Ledger (`gemini_quota_ledger.json`):**
     - Stored at repository root (`d:\chatQa\gemini_quota_ledger.json`).
     - Schema: `{"date": "YYYY-MM-DD" (Pacific Time), "models": {"gemini-2.5-flash": {"used_requests": int, "daily_limit": int, "rpm": int, "last_request_at": iso_str, "exhausted": bool}}, "history": [...]}`.
     - Automatically archives to `"history"` and resets counters when the Pacific date rolls over.
  2. **Per-Execution Evidence Directory (`evidence/exec-<id>/`):**
     - `agent_action_log.json`: Complete array of `AgentActionRecord` dicts (step ID, URL, screen type, action, provider/model provenance, latency, phase timings, retry counts).
     - `execution_summary.json`: Serialized `AgentExecutionResult` (verdict, stop condition, stop reason, conversation history, defects, provenance, performance breakdown).
     - `performance_breakdown.json` & `budget_telemetry.json`: Granular timing metrics.
     - `step_01.png`, `step_02.png`, ...: Full-page or viewport PNG screenshots captured asynchronously per step.
  3. **Suite Reports (`evidence/<suite_id>/`):**
     - `suite_report.json`: Schema-versioned (`1.0`) dump of `ScenarioSuiteResult`.
     - `suite_report.md`: Formatted Markdown audit report with Executive Summary, Requirement Rollups, Scenario Reports, SHA-256 artifact hashes, and Skipped Scenarios.
  4. **Temporary / In-Memory State:**
     - `AgentState`, `QATestMemory`, `TransactionLifecycleTracker`, and `RuntimeErrorTracker` exist in memory during a run and are serialized into `execution_summary.json` at run completion.

---

## 8. AI and Browser Automation Execution Flow

### Step-by-Step Execution Lifecycle
1. **Scenario Generation (`AutonomousScenarioGenerator`):**
   - Takes a `RequirementSpecification` (plain-text requirements, business rules, test data).
   - Calls LLM via `ProviderExecutor` (with deterministic fallback if offline) to generate diverse `QAScenario` variations (`HAPPY_PATH`, `MISSING_REQUIRED_INFO`, `CONTRADICTORY_INFO`, `PREMATURE_CONFIRMATION_TEST`, etc.).
   - `ScenarioPrioritizer` ranks scenarios by risk and novelty and selects a subset according to the active `ExecutionPolicy` (`QUICK`, `STANDARD`, `EXHAUSTIVE`).
2. **Pre-Run Requirement Contract Interpretation (`_interpret_requirements_contract`):**
   - Before step 1, `AutonomousQAAgent` parses raw requirement strings into `StructuredRequirement` objects (identifying `required_facts`, `requires_summary_review`, `requires_explicit_confirmation`, and checking for requirement `ambiguity`). If an unresolvable ambiguity is flagged, the agent immediately halts with `StopCondition.NEEDS_HUMAN`.
3. **Browser Launch & Session Isolation (`PlaywrightAdapter.start_session`):**
   - Launches Chromium with an isolated `BrowserContext` (clean cookies, localStorage, sessionStorage) and injects `_WS_INIT_SCRIPT` to monitor WebSocket transport activity.
   - Navigates to `target_url` and runs `AntiBotChallengeDetector` on the initial page load.
4. **Chatbot Discovery & Navigation (`PageObserver` + `AutonomousQAAgent`):**
   - `PageObserver.observe()` traverses the main document, child `<iframe>` elements, and open `shadowRoot` trees to build a `PageState` containing ranked interactive candidates (`UIElementCandidate`) and screen classification (`LOGIN`, `DASHBOARD`, `CHATBOT_ACTIVE`, `OVERLAY_BLOCKED`).
   - If the chatbot is not yet open, the agent executes `browser_close_overlay`, `browser_type` / `browser_click` (for login forms using bound `CredentialProfile` values), or clicks chat launcher widgets until `chatbot_ready` is true.
5. **User Message Entry & Pre-Send DOM Snapshotting (`PlaywrightAdapter.send_message`):**
   - **Pre-Send Snapshot (`_SNAPSHOT_PRE_SEND_SCRIPT`):** Increments `window.__chatqa_state.sendCount` and stamps **every** existing DOM node (including inside Shadow DOMs) with `data-chatqa-pre-send="<sendId>"`.
   - **Input Resolution:** Resolves the chat input via a 5-tier hierarchy (Explicit selector $\rightarrow$ Semantic Role/Placeholder $\rightarrow$ Scoped Container $\rightarrow$ Stable Attributes $\rightarrow$ Generic `textarea`/`contenteditable` heuristic).
   - **Submission & User Bubble Learning (`_LEARN_USER_BUBBLE_SCRIPT`):** Types the message, clicks send (or presses `Enter`), and polls for up to 2.0s to find the newly created DOM node whose normalized text **strictly equals** (`===`) the sent message (after stripping timestamps and `"You:"` prefixes). Marks the outermost matching user node with `data-chatqa-user-node="true"`.
6. **Bot Response Observation (`PlaywrightAdapter.observe_response`):**
   - Polls `_STREAMING_OBSERVER_SCRIPT` every 100ms up to `initial_response_timeout` (default 15s–30s).
   - Candidate nodes must: (a) be visible and non-empty, (b) **not** carry the current `data-chatqa-pre-send` stamp, (c) **not** be `isUserNode(el)` (by `data-chatqa-user-node` attribute, exact text equality, or user CSS class), and (d) appear after `lastUserNode` in DOM document order (`Node.DOCUMENT_POSITION_FOLLOWING`).
   - Waits for typing indicators (`[aria-busy="true"]`, `.typing-indicator`, etc.) to clear and text to remain unchanged for `stability_window` (1.5s) with DOM mutations quiet for `dom_quiet_window` (0.5s).
7. **Transient Error & Fresh-Session Recovery:**
   - If the bot response matches runtime error patterns (e.g. *"Something went wrong"*, *"500 Internal Server Error"*), the agent waits 5s (`TRANSIENT_RETRY_DELAY_SECONDS`) and resends the exact input once without calling the LLM.
   - If it fails again, the agent opens a brand-new browser context (`new_context()`), replays the user turns from the beginning of the conversation, and checks if the error reproduces.
   - If the fresh session succeeds, the agent swaps to the fresh session and continues silently. If the error reproduces in the fresh session, it records a `Defect` (`REPRODUCIBLE_ERROR_ON_VALID_INPUT`), sets `StopCondition.NEEDS_HUMAN`, and breaks out of the loop immediately.
8. **AI Evaluation & Deterministic Value Resolution:**
   - Each turn, the LLM returns a structured JSON payload containing `semantic_request` (`SemanticChatbotRequest`: `dialogue_act`, `requested_fact_key`, `compound_items`, `dialogue_state`, `bot_claims`, `is_finalized`) and the proposed `AgentAction`.
   - `ValueResolver` deterministically validates and overrides the outgoing message value using `state.test_data` whenever a known fact key is requested, preventing LLM hallucination of test fixture data.
   - `TransactionLifecycleTracker` monitors whether the bot finalized a transaction before presenting a required summary or obtaining explicit user confirmation (`finalized_before_summary`, `finalized_before_user_confirmation`).
9. **Verdict Determination & Precedence (`_validate_oracle_verdict`):**
   - When the conversation reaches completion, the agent runs an Oracle Evaluation prompt auditing each requirement (`SATISFIED`, `VIOLATED`, `NOT_TESTED`).
   - Deterministic guards (`_validate_oracle_verdict`) enforce strict rules:
     - **Rule 0 (Non-Fabrication):** Cannot return `PASS` or `FAIL` if 0 chatbot responses were received (forces `BLOCKED`).
     - **Rule 1–4:** Cannot return `PASS` if mandatory test data facts were never disclosed, if procedural summary/confirmation obligations were violated, or if unresolved runtime errors remain.
     - **Verdict Precedence:** Terminal verdicts like `NEEDS_HUMAN` exit the step loop immediately (`break`) so subsequent actions cannot overwrite them.

### Known Limitations in AI & Browser Automation
1. **Multi-Bubble Bot Replies:** In `_STREAMING_OBSERVER_SCRIPT` (line 2019 of `playwright_adapter.py`), `latestText` only extracts `dedupedEls[botCount - 1].el.innerText`. If a chatbot emits two separate DOM message bubbles in a single turn (e.g., Bubble 1: *"Thanks Ravi!"*, Bubble 2: *"What is your age?"*), only the last bubble is returned in `latestText`.
2. **Closed Shadow DOM & Cross-Origin Iframes:** Open Shadow DOMs (`el.shadowRoot`) and same-origin/accessible frames (`page.frames`) are traversed, but closed Shadow DOMs (`mode: 'closed'`) and cross-origin iframes blocked by strict browser COOP/CORP policies cannot be inspected by injected JS.
3. **LLM Latency on Local CPU:** Running 7B parameter models (`qwen2.5-coder:7b`) on local CPU via Ollama can take 15s–45s per step, which can approach step timeout budgets on long multi-turn conversations.

---

## 9. Testing and Validation

### Actual Test Suite Structure & Execution Results
The test suite under `backend/tests/` was executed in full (`python -m pytest backend/tests/ -v`).

| Metric / Category | Count | Details |
| :--- | :--- | :--- |
| **Total Collected Tests** | **707** | Across 64 test files in `backend/tests/unit/`, `backend/tests/e2e/`, and `backend/tests/benchmark/`. |
| **Passed Tests** | **688** | **100% pass rate** on all non-live tests (`688 passed, 0 failed` in `201.65s`). |
| **Failed Tests** | **0** | Zero failures. |
| **Deselected / Skipped Tests** | **19** | Marked with `@pytest.mark.live` (excluded by default via `addopts = "-m 'not live'"` in `pyproject.toml` to prevent unapproved external network/Gemini API calls). |

### Breakdown by Test Type
1. **Unit & Component Tests (`backend/tests/unit/` — 61 files):**
   - Covers `AgentState`, `ValueResolver`, `ProviderExecutor`, `QuotaLedger`, `AntiBotChallengeDetector` (32 boundary tests), `CredentialProfileManager`, `ExecutionBudgetTracker`, `EvidenceSynthesizer`, `QAReportGenerator`, `ScenarioPrioritizer`, `DeterministicVerifier`, `VerdictPrecedence` (4 tests), and `StaticAnalysis` (3 tests: Ruff `F821`, Pyflakes, AST compile).
2. **Synthetic Browser & Local HTML Fixture Tests (Real Playwright + Chromium):**
   - Runs real headless Chromium via Playwright against:
     - **12 static HTML fixtures** in `backend/tests/fixtures/` (`fixture_a` through `fixture_h`, `fixture_transient_error_retry.html`, `fixture_persistent_error.html`, `fixture_fail_session_then_fresh_succeeds.html`, `fixture_echo_and_timestamp.html`).
     - **15 synthetic web endpoints** served by `synthetic_target/app.py` on a dynamically allocated localhost port (testing clinic, banking, e-commerce, IT helpdesk iframe, streaming tokens, Shadow DOM, and generic inputs).
3. **End-to-End & Benchmark Tests (`backend/tests/e2e/` & `backend/tests/benchmark/` — 5 files):**
   - `test_vertical_slice.py`, `test_autonomous_navigation.py`, `test_autonomous_agent.py`, `test_navigation_benchmark.py`, `test_model_speed_benchmark.py`.
   - Several E2E methods are marked `@pytest.mark.live` (requiring a live local Ollama instance or live Gemini key) and account for the 19 deselected tests during standard offline pytest runs.
4. **Real-World Chatbot Validation (Evoberry `https://www.evoberry.ai/chat/boj59kjb`):**
   - **Distinction from Synthetic Tests:** The 688 passing pytest tests run against **mocked/synthetic local targets** (outbound internet sockets are actively blocked during unit tests by `guard_unit_test_network_and_ollama` in `conftest.py`).
   - **Actual Real-World Evidence:** Real-world validation against Evoberry was performed via `scripts/ground_truth_evoberry.py` (plain Playwright vs. Observer comparison across two 4-turn runs: `"Ravi Kumar"`, `"yes"`, `"Ravi Kumar"`, `"7"`). Those runs proved that the live Evoberry bot responded normally while the pre-Round-6 observer timed out because the bot quoted `"Ravi Kumar"` in its reply. The node-identity and strict-equality fix was implemented in Round 6 and verified against local fixtures (`fixture_f_bot_quotes_user.html`, `fixture_g_identical_consecutive_replies.html`, `fixture_h_short_user_inputs.html`). A new live run against Evoberry was **not** executed in Round 6/7 due to the strict **ZERO Gemini calls / do not run live command** rule.

---

## 10. Git and Development History

* **Current Branch:** `master`
* **Current Commit:** `7bd043a2792accd0f512454ad46e98ac13376737`
* **Git Status:** Clean (`nothing to commit, working tree clean`)
* **Existing Tags:**
  - `checkpoint-round1` (`d500479`)
  - `checkpoint-round3` (`47310a8`)
  - `checkpoint-round4` (`26d0800`)
  - `checkpoint-round5` (`5100010`)
  - `checkpoint-round6` (`7bd043a` — **Latest Checkpoint**)
* **Changes Since `checkpoint-round6`:** None (`HEAD` is at `checkpoint-round6`).
* **Uncommitted Changes:** None.

### Key Historical Commits
| Commit | Tag | Summary |
| :--- | :--- | :--- |
| `7bd043a` | `checkpoint-round6` | Node-identity observer attribution, `NEEDS_HUMAN` error policy & loop `break`, verdict precedence tests, Ruff/Pyflakes static analysis test, dynamic free port in `conftest.py`. |
| `5100010` | `checkpoint-round5` | Smoke honesty, transient error recovery (5s retry + fresh session retry), quota ledger sync (`set_gemini_quota_used.py`), observer robustness. |
| `0f900f5` | — | Round 4 Steps 1–6: message attribution fixes, regression tests, test data hygiene, hardware report. |
| `26d0800` | `checkpoint-round4` | Anti-stall guard, health gate retry, `_build_prompt` extraction, daily quota detection fix. |
| `47310a8` | `checkpoint-round3` | Provider routing policy layer green (640 passing tests). |
| `d500479` | `checkpoint-round1` | Fake HTTP transport under `google-genai` SDK, `StopCondition` mapping. |
| `70b5d25` | — | Milestone 8–10: Evidence intelligence, domain generalization, and oracle evaluation accuracy. |
| `910628d` | — | Milestone 5: `AutonomousQAAgent` — LLM as Brain, Playwright as Hands. |
| `8a3c53e` | — | Initial clean foundation and vertical slice. |

---

## 11. Deployment Readiness Assessment

| Component / Capability | Status | Assessment Details |
| :--- | :--- | :--- |
| **Production Frontend** | **Missing** | No web UI, dashboard, or client application exists. |
| **Production Backend** | **Missing** | Core engine is a CLI tool/Python package; no HTTP API server exposes ChatQA Pro runs. |
| **Database Deployment** | **Missing** | Relies entirely on local disk files (`evidence/`, `gemini_quota_ledger.json`). |
| **Authentication (Platform)** | **Missing** | No user login, JWT/OAuth, API keys, or tenant isolation for ChatQA Pro users. (Target chatbot authentication via `CredentialProfile` is **Implemented**). |
| **Environment Configuration** | **Implemented** | `.env` loader (`credentials.py`), `.env.example`, and `CHATQA_CRED_*` profile variables. |
| **Background Workers** | **Partial** | `ScenarioSuiteRunner` uses in-process `ThreadPoolExecutor` for parallel scenarios, but no distributed worker (Celery/RQ/Dramatiq) exists. |
| **Job Queue** | **Missing** | No Redis/RabbitMQ/SQS task queue for asynchronous browser job scheduling. |
| **Logging & Secret Redaction** | **Implemented** | Central regex-based secret redaction across `logging`, `sys.stdout`, `sys.stderr`, and `sys.excepthook` (`credentials.py`). |
| **Monitoring & Telemetry** | **Partial** | Rich per-run JSON telemetry (`performance_breakdown.json`, `budget_telemetry.json`, `agent_action_log.json`), but no Prometheus/OpenTelemetry/Sentry export. |
| **Error Handling** | **Implemented** | Structured `StopCondition` taxonomy (17 terminal states), transient retry, fresh-session retry, and execution budget timeouts. |
| **Security Controls** | **Implemented (Engine)** | Anti-bot boundary (`AntiBotChallengeDetector`), credential sanitization, isolated browser contexts, and pytest socket guard. |
| **Deployment Documentation** | **Missing** | No `Dockerfile`, `docker-compose.yml`, Kubernetes manifests, or deployment runbooks. |

---

## 12. Security Gaps & Known Bugs / Limitations

### Security Gaps (For Production / Multi-Tenant Context)
1. **SSRF (Server-Side Request Forgery) Risk if Exposed as a Service:** `ExternalTargetConfig` validates `http://` and `https://` schemes, and allows `localhost` / `127.0.0.1` for local testing. In a cloud SaaS deployment, a user could supply internal cloud metadata URLs (e.g., `http://169.254.169.254`) or internal private network IPs (`10.x.x.x`, `192.168.x.x`) unless private IP ranges are explicitly blocked in production mode.
2. **Plaintext Secrets in Environment:** Target credentials (`CHATQA_CRED_*`) are read from `.env` / environment variables in plaintext. A multi-tenant platform requires encrypted secret storage (e.g., AWS KMS / HashiCorp Vault / encrypted DB columns).
3. **File-System Race Conditions on Quota Ledger:** `QuotaLedger` uses atomic `.tmp` file replacement (`temp_path.replace(self.ledger_path)`), which is safe for sequential runs but lacks an OS file lock (`fcntl`/`msvcrt`) if multiple worker processes update `gemini_quota_ledger.json` simultaneously.

### Known Bugs & Technical Debt
1. **Multi-Bubble Bot Responses Truncated to Last Bubble (`playwright_adapter.py:2019`):** When a chatbot replies with multiple consecutive message bubbles in a single turn, `_STREAMING_OBSERVER_SCRIPT` sets `latestText = (lastItem.el.innerText || '').trim()`, discarding earlier bubbles from the same turn.
2. **Inconsistent `Defect` Instantiation on Oracle Failures (`autonomous_qa_agent.py`):** While `REPRODUCIBLE_ERROR_ON_VALID_INPUT` creates a `Defect` object in `state.defects`, standard requirement violations detected by the Oracle (`StopCondition.FAIL`) set `state.stop_reason` and `oracle_evaluation` without populating `state.defect` / `state.defects`.
3. **Minimal `Defect` Schema (`domain/models/defect.py`):** `Defect` currently lacks standardized enum classifications (`FUNCTIONAL_BUG`, `HALLUCINATION`, `WORKFLOW_FAILURE`, `SAFETY_VIOLATION`, `PERFORMANCE_ISSUE`), embedded conversation transcripts, and `final_verdict` fields.
4. **Deprecated Helper Warnings:** 165 `DeprecationWarning`s are emitted during test runs from legacy regex helpers (`_detect_requested_known_fact`, `_parse_compound_fact_requests`, `ChatbotReadinessDetector.assess_readiness`) and `websockets.legacy` in uvicorn.

---

## 13. Gap Analysis: Current State vs. Multi-Tenant Self-Service SaaS

| Priority | Gap Category | Current State (CLI Engine) | Required State (Multi-Tenant SaaS) |
| :--- | :--- | :--- | :--- |
| **CRITICAL** | **Backend API Layer** | CLI-only (`cli.py`). | FastAPI REST/WebSocket API for projects, test suites, live run streaming, and report retrieval. |
| **CRITICAL** | **Database & Persistence** | Local JSON/Markdown files in `evidence/`. | PostgreSQL database (Tenants, Users, Projects, Requirements, Scenarios, TestRuns, Defects, Artifacts) + S3/Blob storage for screenshots. |
| **CRITICAL** | **Asynchronous Job Queue** | Synchronous CLI or in-process threads. | Distributed task queue (Celery / Dramatiq + Redis) managing isolated Playwright browser worker containers. |
| **CRITICAL** | **SSRF & Network Isolation** | Allows `localhost` and arbitrary URLs. | Strict egress firewall / DNS resolution filter blocking RFC1918 private networks and cloud metadata endpoints (`169.254.169.254`). |
| **HIGH** | **Web Frontend Dashboard** | None. | React / Next.js dashboard for configuring targets, viewing live conversation traces, inspecting screenshots, and exporting reports. |
| **HIGH** | **Authentication & Multi-Tenancy** | None (single local user). | User authentication (OAuth2 / JWT), Organization/Tenant isolation, and encrypted vault storage for target chatbot credentials. |
| **HIGH** | **Unified Defect Taxonomy & Reporting** | `Defect` only created on reproducible runtime errors; basic fields. | Standardized 8-class `DefectClassification` enum synthesized across all failure paths (`FAIL` and `NEEDS_HUMAN`) with severity distributions in reports. |
| **HIGH** | **Multi-Bubble Observer Support** | Observer returns only the last bubble of a multi-bubble turn. | Concatenate all post-send bot bubbles in DOM order (`allTexts.join('\n\n')`) so compound replies are never lost. |
| **MEDIUM** | **Containerization & CI/CD** | Host Python + local Playwright install. | Official `Dockerfile` (with Playwright Chromium dependencies pre-installed), `docker-compose.yml`, and GitHub Actions CI workflow. |
| **FUTURE** | **Scheduled Runs & Webhooks** | Manual CLI invocation. | Cron-scheduled regression runs, Slack/Webhook alerts, and CI/CD integration (GitHub Actions / GitLab CI trigger API). |

---

## 14. Recommended Next Development Phases (Roadmap)

### Phase 1: Core Engine Reliability & Defect Completeness (Immediate — Round 7 Scope)
1. **Multi-Bubble Observer Fix:** Update `_STREAMING_OBSERVER_SCRIPT` in `playwright_adapter.py` to join all new post-send bot bubbles (`allTexts.join('\n\n')`) and add fixtures/tests for multi-bubble, streaming, delayed, and Shadow DOM responses.
2. **Standardized Defect Classification & Synthesis:** Expand `Defect` (`defect.py`) and `DefectSynthesizer` (`defect_synthesizer.py`) to support the 8 canonical classifications (`FUNCTIONAL_BUG`, `INCORRECT_RESPONSE`, `HALLUCINATION`, `WORKFLOW_FAILURE`, `REPRODUCIBLE_ERROR_ON_VALID_INPUT`, `SAFETY_VIOLATION`, `PERFORMANCE_ISSUE`, `NEEDS_HUMAN`) with all 9 required fields, and wire `AutonomousQAAgent` to synthesize `Defect` records on all `FAIL` and `NEEDS_HUMAN` terminations.
3. **Enhanced Reporting:** Update `QAReportGenerator` (`report_generator.py`) to include `Scenarios Needs-Human`, a Defect Classification Summary table, a Severity Distribution table, and full Defect Reproduction & Transcript sections in `suite_report.md` and `suite_report.json`.
4. **Live Target Validation:** Execute controlled, quota-approved validation against Evoberry and diverse chatbot layouts.

### Phase 2: Service Layer, Database & Containerization (Round 8)
1. Introduce SQLAlchemy + PostgreSQL (or SQLite for local dev) models mirroring `ScenarioSuiteResult`, `AgentExecutionResult`, and `Defect`.
2. Build a FastAPI production backend (`backend/app/interfaces/api.py`) exposing endpoints to create projects, trigger test runs, poll status, and fetch JSON/Markdown reports.
3. Add `Dockerfile` and `docker-compose.yml` packaging the API server, Redis, Celery browser workers, and PostgreSQL.

### Phase 3: Self-Service Web Dashboard & Multi-Tenant Security (Round 9+)
1. Build a Next.js / React frontend dashboard for managing requirement specifications, test data fixtures, live execution logs, and visual screenshot timelines.
2. Implement tenant authentication, encrypted credential profile storage, and SSRF egress filtering for browser workers.
