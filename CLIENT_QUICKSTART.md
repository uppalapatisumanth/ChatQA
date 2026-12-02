# ChatQA Studio — Quick Start Guide

ChatQA is an autonomous AI testing studio for web chatbots across any industry (Healthcare, E-Commerce, Banking, SaaS/IT Support, or Custom portals). Paste any URL, describe what to test (or upload an Excel/CSV sheet), watch the live browser interact with the chatbot in real time, and download a Markdown bug report with step screenshots.

---

## 1. Prerequisites

- **Windows 10/11** with **Google Chrome** installed
- **Python 3.11+** (`python --version`)
- Dependencies installed once:
  ```powershell
  pip install -e .
  playwright install chromium
  ```

---

## 2. Add Your Own API Key Right Inside the UI (30 Seconds — No `.env` Editing Needed!)

1. Double-click **`start_chatqa.bat`** — ChatQA opens automatically at **`http://127.0.0.1:8787`**.
2. On first launch (or anytime in **`⚙ Engines → My API Keys`**), paste your **own** key and click **Save Key**:

| Engine | Speed | Cost | Setup |
|---|---|---|---|
| **Groq / OpenAI-Compat** *(Recommended)* | ~1–2s / step | Free tier | Get a free key at `console.groq.com/keys` and paste it in **⚙ Engines → Groq API Key** |
| **Google Gemini Cloud** | ~2–4s / step | Free / Paid | Get a key at `aistudio.google.com/apikey` and paste it in **⚙ Engines → Gemini API Key** |
| **Local Ollama** | Free & Private | $0 forever | Install Ollama, run `ollama pull qwen2.5:3b` (zero API keys needed) |

> **🔒 100% Local & Private By Design:**
> - ChatQA binds **strictly to `127.0.0.1`** on your own computer — **no shared cloud server, no central database, and zero cross-user data leakage**.
> - Your API keys are saved **only** to your local `.env` file (which is excluded by `.gitignore` and never uploaded to GitHub or any cloud).
> - All browser logins, chat transcripts, bug reports, and screenshots stay **100% on your own PC** in local `evidence/` — and you can delete any run anytime from **◷ History → 🗑 Delete**.

---

## 3. Launch ChatQA Studio

Double-click **`start_chatqa.bat`** (no CMD or PowerShell typing required).  
Your browser will open automatically at **`http://127.0.0.1:8787`**.

---

## 4. Run Your First Live Test

1. **Paste Target URL** into the top bar — try our ready-to-test public demo chatbot **`https://www.evoberry.ai/chat/boj59kjb`** (or paste your own chatbot URL).
2. **Describe What to Test** in plain English (you can even include phone numbers or visit reasons right in the sentence!) — or pick a starter sector chip (`Healthcare`, `E-Commerce`, `Banking`, `SaaS / IT`, `Custom`).
   - Click **`Test Data & Rules`** to view/edit fields or click **`Auto-Fill`** to refresh names, parent/guardian names, phone numbers, emails, and DOBs automatically.
   - Or click **`Excel / CSV`** (or open **`Suites & Excel`**) to upload a `.xlsx` / `.csv` test sheet. Put **`AUTO`** or **`NEW`** in any cell to generate fresh data automatically, and reference `{{new_phone}}` / `{{new_name}}` in follow-up rows to chain *New User → Existing User* scenarios.
3. Click **`Run Live Test`**:
   - **Public sites (no login):** Testing starts immediately.
   - **Sites with Login or Pre-Chat Forms (`Smart Auto`):** ChatQA opens the **Interactive Live Browser** right inside the UI (and pops up Chrome locally). Click & type directly inside the Live Browser to sign in, optionally click **`🎯 Show Area`** to highlight the chatbot area, then click **`▶ ChatQA Take Over`**!
4. **Watch Live & Export Report:**
   - Watch the real browser interface stream live in **`Live Browser`**, inspect every step in **`Live Activity`**, or browse saved **`Screenshots`**.
   - Click **`Copy Bug`** or **`Download .md`** for a ready-to-share Jira/GitHub bug report.

---

## 5. Where Evidence & Bug Reports Are Saved

Every run automatically saves its artifacts under:
```text
evidence/<execution_id>/
  ├── step_001.png, step_002.png, ...   (Step-by-step screenshots)
  ├── execution_summary.json            (Full verdict, steps, timings & defects)
  └── bug_report.md                     (Formatted Markdown QA report)
```
Reopen any past run anytime from the **`History`** tab.

---

## 6. Quota & Engine Fallback

If a cloud provider hits a daily quota cap or temporary overload (`503`), ChatQA pauses cleanly without losing your browser session and offers 1-click switching to **Groq**, **Local Ollama**, another model, or another in-memory API key.
