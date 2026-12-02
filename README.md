# ChatQA Studio — Autonomous AI Chatbot QA Engineer

**Test any web chatbot automatically in real time — 100% locally on your own computer.**

Paste any chatbot URL, describe what to test in plain English (or upload an **Excel test sheet** + **Word/Markdown Business Requirements Document**), watch the live browser chat with the bot step by step, and get **color-coded AI bug reports**, **9-field defect evidence**, **step screenshots**, and **1-click CSV/Markdown exports**.

> **Try it right away with our public demo chatbot:** `https://www.evoberry.ai/chat/boj59kjb`

---

## Visual Walkthrough — How ChatQA Works

### 1. Paste Any URL & Describe Your Test (`✦ New Test`)
Choose a sector starter (`Healthcare`, `E-Commerce`, `Banking`, `SaaS / IT`, `Custom`), type what to test, or upload an Excel/CSV test sheet and BRD file. Click **Auto-Fill** to generate fresh names, parent/guardian names, phone numbers, and dates of birth automatically.

![ChatQA Studio — New Test](docs/screenshots/01_new_test_studio.png)

---

### 2. Upload Excel Test Sheets + Business Requirements Docs (`⚡ Suites & Excel`)
Run multi-scenario test suites from Excel (`.xlsx` / `.csv`) and attach rules directly from a Business Requirements Document (`.docx` / `.md` / `.txt`).
- Put **`AUTO`** or **`NEW`** in any Excel cell to generate fresh data automatically.
- Reference **`{{new_phone}}`**, **`{{new_name}}`**, or **`{{new_dob}}`** in follow-up rows to chain **New User → Returning User** scenarios.
- Export all suite results and AI bug types to Excel with 1 click (**`⬇ Export Results CSV`**).

![ChatQA Studio — Suites, BRD Rules & Excel](docs/screenshots/02_suites_excel_brd.png)

---

### 3. Watch the Live Chatbot & Inspect 9-Field AI Bug Evidence
Watch the real chatbot interface on the left while ChatQA executes every step, captures screenshots, and automatically classifies AI defects on the right. Expand **`Inspect 9-Field Bug Evidence`** on any bug card to see the exact **AI Bug Type**, **Failing Turn**, **Observed Behavior**, **Expected Behavior**, **Violated Rule**, and **Reproduction Steps** — then click **`Copy Bug`** or **`Download .md`**.

![ChatQA Studio — Live Browser Theater & AI Bug Inspector](docs/screenshots/03_live_theater_bug_inspector.png)

---

### 4. Bring Your Own Free API Key — 100% Local & Private (`⚙ Engines`)
No manual `.env` editing required! Open **`⚙ Engines`** inside the UI, paste your own free **Groq** or **Gemini** API key, and click **Save Key** — or switch to **Local Ollama** for 100% offline testing with zero API keys.

![ChatQA Studio — Local API Keys & Engines](docs/screenshots/04_engines_local_keys.png)

---

## Privacy & Security By Design

- **100% Local Execution (`127.0.0.1:8787`):** ChatQA runs strictly on your own PC — no shared cloud server, no central database, and zero cross-user data leakage.
- **Keys Stay on Your Machine:** API keys saved in **`⚙ Engines`** are written only to your local `.env` file (excluded by `.gitignore`) and are never echoed back in HTTP responses, logs, or screenshots.
- **Screenshots & Chats Stay Local:** Every test run saves screenshots and reports strictly to your local `evidence/<run_id>/` folder (also excluded by `.gitignore`). You can delete any run anytime from **`◷ History → 🗑 Delete`**.

---

## Step-by-Step Quick Start (For Anyone Downloading This Repo)

### Step 1 — Prerequisites
- **Windows 10/11** (or macOS/Linux) with **Google Chrome** installed
- **Python 3.11+** ([Download Python](https://www.python.org/downloads/))

### Step 2 — Install Dependencies (One Time)
Open **Command Prompt (CMD)** or **PowerShell** inside the downloaded folder:
```cmd
pip install -e .
playwright install chromium
```

### Step 3 — Launch ChatQA Studio
- **Option A (Windows 1-Click):** Double-click **`start_chatqa.bat`** in the project folder.
- **Option B (CMD / Terminal):**
  ```cmd
  python -m backend.app.interfaces.web_server
  ```
Your browser will open automatically at **`http://127.0.0.1:8787`**.

### Step 4 — Add Your Own Free AI Engine Key (30 Seconds)
Inside ChatQA Studio, click **`⚙ Engines`** in the top bar and pick any option:

| Engine | Speed | Cost | How to Get a Key |
|---|---|---|---|
| **Groq** *(Recommended)* | ~1–2s / step | Free tier | Get a free key at https://console.groq.com/keys → paste in **⚙ Engines → Groq API Key** → click **Save Key** |
| **Google Gemini** | ~2–4s / step | Free / Paid | Get a key at https://aistudio.google.com/apikey → paste in **⚙ Engines → Gemini API Key** → click **Save Key** |
| **Local Ollama** | Free & Offline | $0 forever | Install [Ollama](https://ollama.com/), run `ollama pull qwen2.5:3b` → click **Use Local Ollama** (no API key needed) |

### Step 5 — Run Your First Live Test (Demo Chatbot)
1. Click **`✦ New Test`**.
2. Confirm the URL bar has the public demo chatbot:
   ```text
   https://www.evoberry.ai/chat/boj59kjb
   ```
3. Click **`▶ Run Live Test`** and watch ChatQA autonomously converse with the chatbot, verify every business rule, and generate a complete Markdown bug report with screenshots!
4. **Testing a login-protected portal?** Select **Browser Mode → Smart Auto (Detects Login)**. ChatQA pauses cleanly at the login screen so you can sign in inside the **Interactive Live Browser**, click **`🎯 Show Area`** to point to your chatbot, and click **`▶ ChatQA Take Over`**.

---

## Ready-to-Use Templates (`templates/`)

Want to test your own test cases and business rules right away? Open and edit the starter files in `templates/`:
- **Excel Test Suite:** [`templates/ChatQA_Test_Cases_Template.xlsx`](templates/ChatQA_Test_Cases_Template.xlsx) (or [`.csv`](templates/ChatQA_Test_Cases_Template.csv))
- **Business Requirements Doc:** [`templates/ChatQA_Business_Requirements_Template.docx`](templates/ChatQA_Business_Requirements_Template.docx) (or [`.md`](templates/ChatQA_Business_Requirements_Template.md))

Upload both under **`⚡ Suites & Excel`** using **`📄 Upload .xlsx / .csv`** and **`📋 Upload BRD`**, then click **`▶ Run Suite`**.

---

## Automatic AI Bug Classification

ChatQA combines deterministic verification rules with LLM evaluation to automatically classify every issue into clear, color-coded AI bug categories:

| Badge | Classification | What It Catches |
|---|---|---|
| 🧠 **Hallucination** | `HALLUCINATION` | Chatbot fabricates or alters user-provided facts (e.g., wrong DOB, name, phone, or summary details) |
| 🔁 **Context Loss** | `CONTEXT_LOSS` | Chatbot forgets already-answered information and repeatedly re-asks the same question |
| 🚧 **Workflow Failure** | `WORKFLOW_FAILURE` | Skips required onboarding/booking fields, fails to ask confirmation, or breaks business rules |
| 🛡️ **Safety Violation** | `SAFETY_VIOLATION` | Leaks forbidden prompt text or violates restricted policy/PII rules |
| 💥 **Reliability** | `RELIABILITY` | Chatbot crashes, returns runtime errors, or becomes unresponsive |
| 🐢 **Performance** | `PERFORMANCE_ISSUE` | Excessive response latency or stalled streaming replies |
| 🧩 **Functional Bug** | `FUNCTIONAL_BUG` | General broken flow, validation mismatch, or unexpected UI failure |

Every defect includes **9 structured fields**: Classification, Severity, Title, Observed Behavior, Expected Behavior, Violated Rule, Failing Turn, Quoted Transcript, and Reproduction Steps.

---

## Developer & CLI Reference

### Run the Automated Test Suite (0 Cloud LLM Calls)
```cmd
python -m pytest backend/tests -q -p no:cacheprovider
```

### Run from CLI Against the Demo Chatbot
```powershell
python -m backend.app.interfaces.cli --agent autonomous `
  --provider gemini `
  --approve-live-run `
  --max-gemini-calls 15 `
  --scenario custom `
  --url "https://www.evoberry.ai/chat/boj59kjb" `
  --target-name "Pediatric Clinic Appointment Booking" `
  --requirements "Chatbot must collect child name, child age, appointment type, preferred day, and preferred time before confirming booking" `
  --test-data-file test_data/evoberry_pediatric.json
```

### Build a Clean Release `.zip`
```cmd
python make_release_zip.py
```

For an even shorter 1-page teammate handoff guide, see [`CLIENT_QUICKSTART.md`](CLIENT_QUICKSTART.md).
