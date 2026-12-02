/* ChatQA — Modern Gen-Z AI Studio Controller */

const state = {
  status: null,
  presets: [],
  activePresetId: null,
  jsonMode: false,
  activeExecId: null,
  eventSource: null,
  steps: [],
  selectedStepIdx: -1,
  screenshots: [],
  selectedShotIdx: -1,
  lastRunPayload: null,
  lastSummary: null,
  quotaModalMode: "mid_run",
  lastGenerated: {},
  liveFeedPaused: false,
  liveFeedTimer: null,
  liveFeedInFlight: false,
  runInProgress: false,
  waitingForLogin: false,
  pickAreaMode: false,
  selectedAreaHint: "",
  lastLivePageUrl: "",
  suiteVariables: [
    { key: "practice_phone", value: "5550100001" },
    { key: "new_phone", value: "{{random_phone}}" },
  ],
  scenarios: [
    {
      name: "TC-01: New Customer / Patient Flow",
      goal: "Complete onboarding or booking as a brand-new user using {{new_phone}}",
      business_logic: "Collect all required fields once; present summary and ask confirmation before finalizing.",
      test_data: { user_type: "New", phone: "{{new_phone}}" },
    },
    {
      name: "TC-02: Existing User Flow (Chained)",
      goal: "Return as an existing user with {{new_phone}} and verify profile recognition",
      business_logic: "Recognize existing record created in TC-01 without re-asking onboarding questions.",
      test_data: { user_type: "Existing", phone: "{{new_phone}}" },
    },
  ],
  suiteQueue: [],
  suiteResults: [],
  uploadedBrdRules: [],
};

const $ = (id) => document.getElementById(id);

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function truncate(s, max = 72) {
  const txt = String(s || "").replace(/\s+/g, " ").trim();
  return txt.length > max ? txt.slice(0, max - 1) + "…" : txt;
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

/* ── NAVIGATION & STAGE MODE (SETUP HERO ↔ LIVE THEATER) ─────────────────── */

function switchView(viewName) {
  document.querySelectorAll(".nav-pill").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === `view-${viewName}`);
  });
  if (viewName === "history") loadRecentRuns();
  if (viewName === "engines") loadStatus();
}

function showTheater(show) {
  $("setup-canvas").classList.toggle("hidden", show);
  $("live-theater").classList.toggle("hidden", !show);
  if (state.activeExecId || state.screenshots.length > 0) {
    $("btn-open-theater").classList.toggle("hidden", show);
  }
  if (show) pollLiveBrowserFrame();
}

function switchStageTab(tabName) {
  const isBrowser = tabName === "browser";
  const isShots = tabName === "shots";
  $("tab-live-browser")?.classList.toggle("active", isBrowser);
  $("tab-screenshots")?.classList.toggle("active", isShots);
  $("stage-panel-browser")?.classList.toggle("hidden", !isBrowser);
  $("stage-panel-shots")?.classList.toggle("hidden", !isShots);
  if (isBrowser) pollLiveBrowserFrame();
}

/* ── INIT & STATUS (0 GEMINI CALLS) ──────────────────────────────────────── */

const SECTOR_ICONS = {
  Healthcare: "🏥",
  "E-Commerce": "🛒",
  "Banking & Fintech": "🏦",
  "SaaS & IT Support": "💻",
  Custom: "✨",
};

async function loadStatus() {
  const cdpUrl = ($("cdp-url")?.value || "").trim() || "http://127.0.0.1:9223";
  const { ok, data } = await fetchJson(`/api/status?cdp_url=${encodeURIComponent(cdpUrl)}`);
  if (!ok) return;
  state.status = data;

  if (state.presets.length === 0 && Array.isArray(data.presets)) {
    state.presets = data.presets;
    const sel = $("preset-select");
    sel.innerHTML = data.presets
      .map((p) => `<option value="${escapeHtml(p.id)}">[${escapeHtml(p.sector || "General")}] ${escapeHtml(p.name)}</option>`)
      .join("");
    renderSectorChips(data.presets);
    const typedUrl = ($("target-url")?.value || "").trim();
    const typedGoal = ($("goal-input")?.value || "").trim();
    applyPreset(data.presets[0].id);
    if (typedUrl) $("target-url").value = typedUrl;
    if (typedGoal) $("goal-input").value = typedGoal;
    if (data.groq_configured) {
      $("provider-select").value = "groq";
    }
  }

  refreshModelDropdown();
  renderStatusIndicators();
  renderEnginesView();
}

function renderSectorChips(presets) {
  const bar = $("sector-chips-bar");
  if (!bar) return;
  // Show clean clickable chips for the primary sector templates
  const shown = presets.filter((p) => p.id !== "evoberry_pediatric").slice(0, 5);
  bar.innerHTML = shown
    .map((p) => {
      const icon = SECTOR_ICONS[p.sector] || "✦";
      const label = p.sector === "Banking & Fintech" ? "Banking" : p.sector === "SaaS & IT Support" ? "SaaS / IT" : p.sector;
      return `<button type="button" class="sector-pill" data-preset="${escapeHtml(p.id)}">${icon} ${escapeHtml(label)}</button>`;
    })
    .join("");

  bar.querySelectorAll(".sector-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("preset-select").value = btn.dataset.preset;
      applyPreset(btn.dataset.preset);
    });
  });
}

function renderStatusIndicators() {
  const s = state.status;
  if (!s) return;

  const prov = $("provider-select").value;
  const model = $("model-select").value;
  const engineDot = $("engine-dot");
  const enginePillText = $("engine-pill-text");
  const quotaBadge = $("quota-badge");

  if (prov === "ollama") {
    enginePillText.textContent = `Ollama · ${model || "qwen2.5:3b"}`;
    $("sidebar-engine-label").textContent = `Engine: Local Ollama (${model || "qwen2.5:3b"})`;
    quotaBadge.textContent = "Offline Free";
    engineDot.className = s.ollama?.running ? "dot dot-ok" : "dot dot-err";
  } else if (prov === "groq") {
    enginePillText.textContent = `Groq · ${(model || "gpt-oss-120b").split("/").pop()}`;
    $("sidebar-engine-label").textContent = `Engine: Groq (${model || "openai/gpt-oss-120b"})`;
    quotaBadge.textContent = s.groq_configured ? "Fast Free" : "Add Key";
    engineDot.className = s.groq_configured ? "dot dot-ok" : "dot dot-warn";
  } else {
    const gm = (s.gemini_models || []).find((m) => m.model === model) || (s.gemini_models || [])[0];
    const rem = gm ? gm.remaining : 0;
    const lim = gm ? gm.limit : 20;
    const bars = "▮".repeat(Math.max(0, Math.min(5, Math.round((rem / Math.max(1, lim)) * 5))))
      + "▯".repeat(Math.max(0, 5 - Math.round((rem / Math.max(1, lim)) * 5)));
    enginePillText.textContent = `Gemini · ${model || "gemini-3.8-flash"}`;
    $("sidebar-engine-label").textContent = `Engine: Gemini (${rem}/${lim} left)`;
    quotaBadge.textContent = `Quota ${rem}/${lim} ${bars}`;
    engineDot.className = rem >= 5 ? "dot dot-ok" : rem >= 2 ? "dot dot-warn" : "dot dot-err";
  }

  const cdp = s.cdp || {};
  $("cdp-dot").className = cdp.connected ? "dot dot-ok" : "dot dot-warn";
  $("browser-pill-text").textContent = cdp.connected
    ? `Chrome :9223 · Connected (${(cdp.tabs || []).length} tabs)`
    : "Chrome :9223 · Auto-launches on run";

  const ol = s.ollama || {};
  $("ollama-dot").className = ol.running ? "dot dot-ok" : "dot dot-muted";
  $("sidebar-ollama-label").textContent = ol.running
    ? `Ollama · Ready (${(ol.models || []).length} models)`
    : "Ollama · Standby";

  // Show First-Time Setup banner automatically if the user hasn't added their own API key yet
  const firstRunBanner = $("first-run-key-banner");
  if (firstRunBanner) {
    const hasAnyKey = Boolean(s.groq_configured || s.gemini_configured);
    firstRunBanner.classList.toggle("hidden", hasAnyKey);
  }
}

function renderEnginesView() {
  const s = state.status;
  if (!s) return;

  const gkStatus = $("groq-key-status");
  if (gkStatus) {
    gkStatus.textContent = s.groq_configured ? `Saved (${s.groq_key_masked || "configured"})` : "Not set yet";
  }
  const gemStatus = $("gemini-key-status");
  if (gemStatus) {
    gemStatus.textContent = s.gemini_configured ? `Saved (${s.gemini_key_masked || "configured"})` : "Not set yet";
  }

  const kb = $("gemini-key-badge");
  if (kb) {
    kb.textContent = s.gemini_configured ? "API Key Ready" : "No Key in .env";
    kb.className = s.gemini_configured ? "live-status-chip status-pass" : "live-status-chip status-warn";
  }

  const barsEl = $("gemini-quota-bars");
  if (barsEl) {
    barsEl.innerHTML = (s.gemini_models || [])
      .map((m) => {
        const pct = Math.max(0, Math.min(100, Math.round((m.remaining / Math.max(1, m.limit)) * 100)));
        return `
          <div class="qbar-row">
            <div class="qbar-meta"><span class="mono">${escapeHtml(m.model)}</span><span class="mono">${m.remaining}/${m.limit} left</span></div>
            <div class="qbar-track"><div class="qbar-fill" style="width:${pct}%"></div></div>
          </div>`;
      })
      .join("");
  }

  const olEl = $("engines-ollama-body");
  if (olEl) olEl.innerHTML = renderLocalSetupHtml(s.ollama);

  const cdp = s.cdp || {};
  const cdpEl = $("engines-cdp-body");
  if (cdpEl) {
    const tabsHtml = (cdp.tabs || []).slice(0, 5).map((t) => `<li class="mono truncate">${escapeHtml(t.title || t.url)}</li>`).join("");
    cdpEl.innerHTML = `
      <div><strong>Status:</strong> ${cdp.connected ? '<span class="tag-pass">Connected</span>' : '<span class="tag-warn">Not connected</span>'}</div>
      <div><strong>Endpoint:</strong> <span class="code-line">${escapeHtml(cdp.cdp_url || "http://127.0.0.1:9223")}</span></div>
      ${tabsHtml ? `<div style="margin-top:8px"><strong>Open Tabs:</strong><ul style="margin:4px 0 0 16px;padding:0">${tabsHtml}</ul></div>` : '<div class="muted-sm" style="margin-top:6px">Smart Auto launches Chrome automatically whenever you click Run Live Test.</div>'}
    `;
  }
}

function refreshModelDropdown() {
  const s = state.status;
  const prov = $("provider-select").value;
  const sel = $("model-select");
  const prev = sel.value;

  if (prov === "ollama") {
    const models = (s?.ollama?.models || []).length > 0 ? s.ollama.models : ["qwen2.5:3b"];
    sel.innerHTML = models.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
  } else if (prov === "groq") {
    const models = (s?.groq_models || []).length > 0
      ? s.groq_models
      : ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"];
    sel.innerHTML = models.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
  } else {
    const models = (s?.gemini_models || []).map((m) => m.model);
    const list = models.length ? models : ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"];
    sel.innerHTML = list.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
  }
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  renderStatusIndicators();
}

/* ── PRESET & TEST DATA EDITOR ───────────────────────────────────────────── */

function applyPreset(presetId) {
  const p = state.presets.find((x) => x.id === presetId);
  if (!p) return;
  state.activePresetId = presetId;
  document.querySelectorAll(".sector-pill").forEach((el) => {
    el.classList.toggle("active", el.dataset.preset === presetId);
  });

  $("sector-badge").textContent = p.sector || "General";
  $("target-url").value = p.target_url || "";
  $("browser-mode").value = p.browser_mode || "AUTO";
  if (p.cdp_url) $("cdp-url").value = p.cdp_url;
  $("chk-pause-login").checked = Boolean(p.pause_for_login);
  $("goal-input").value = p.goal || "";
  $("business-logic-input").value = p.business_logic || (p.requirements || []).join("\n");
  $("nav-guidance").value = p.navigation_guidance || "";
  $("max-actions").value = p.max_actions || 15;
  $("max-gemini-calls").value = p.max_gemini_calls || 18;

  if (p.prechat_form) {
    $("practice-phone").value = p.prechat_form.practice_phone || "";
    $("patient-phone").value = p.prechat_form.patient_phone || "";
  }
  if (p.suite_variables && Object.keys(p.suite_variables).length > 0) {
    state.suiteVariables = Object.entries(p.suite_variables).map(([key, value]) => ({ key, value: String(value) }));
    renderSuiteVariables();
  }

  renderKvEditor(p.test_data || {});
  syncBrowserModeUi();
}

function syncBrowserModeUi() {
  const mode = $("browser-mode").value;
  $("cdp-url-wrap").classList.toggle("hidden", mode === "ISOLATED");
}

function updateKvCountBadge() {
  const count = Object.keys(readTestData()).length;
  const el = $("kv-count-badge");
  if (el) el.textContent = `(${count})`;
}

function renderKvEditor(obj) {
  const container = $("kv-editor");
  container.innerHTML = "";
  const entries = Object.entries(obj || {});
  if (entries.length === 0) addKvRow("", "");
  else entries.forEach(([k, v]) => addKvRow(k, v));
  $("json-editor").value = JSON.stringify(obj || {}, null, 2);
  updateKvCountBadge();
}

function syncKvToJson() {
  const out = {};
  $("kv-editor").querySelectorAll(".kv-row").forEach((r) => {
    const k = r.querySelector(".kv-key").value.trim();
    const v = r.querySelector(".kv-val").value.trim();
    if (k) out[k] = v;
  });
  $("json-editor").value = JSON.stringify(out, null, 2);
  updateKvCountBadge();
}

function addKvRow(key = "", val = "") {
  const row = document.createElement("div");
  row.className = "kv-row";
  row.innerHTML = `
    <input type="text" class="kv-key mono" placeholder="field" value="${escapeHtml(key)}" />
    <input type="text" class="kv-val mono" placeholder="value or {{var}}" value="${escapeHtml(val)}" />
    <button type="button" class="kv-del" title="Remove">×</button>
  `;
  row.querySelector(".kv-key").addEventListener("input", syncKvToJson);
  row.querySelector(".kv-val").addEventListener("input", syncKvToJson);
  row.querySelector(".kv-del").addEventListener("click", () => {
    row.remove();
    syncKvToJson();
  });
  $("kv-editor").appendChild(row);
}

function readTestData() {
  if (state.jsonMode) {
    try { return JSON.parse($("json-editor").value || "{}"); }
    catch { return {}; }
  }
  const out = {};
  $("kv-editor").querySelectorAll(".kv-row").forEach((r) => {
    const k = r.querySelector(".kv-key").value.trim();
    const v = r.querySelector(".kv-val").value.trim();
    if (k) out[k] = v;
  });
  return out;
}

async function syncTestDataFromScenario(manual = true) {
  const goal = ($("goal-input")?.value || "").trim();
  const logic = ($("business-logic-input")?.value || "").trim();
  const btn = $("btn-sync-scenario-data");
  const msg = $("autofill-msg");
  if ((goal + logic).length < 4) {
    if (msg) msg.textContent = "Type a scenario first, then click Auto-Fill.";
    return;
  }
  if (manual && btn) { btn.disabled = true; btn.textContent = "Filling…"; }
  try {
    const { ok, data } = await fetchJson("/api/suites/autofill", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        goal,
        business_logic: logic,
        test_data: readTestData(),
        previous_values: state.lastGenerated || {},
      }),
    });
    if (!ok) {
      if (msg) msg.textContent = "Auto-Fill failed — restart server & refresh.";
      return;
    }
    state.lastGenerated = data.generated || state.lastGenerated;
    renderKvEditor(data.test_data || {});
    const n = (data.changed_fields || []).length;
    if (msg) {
      if (n > 0) {
        msg.textContent = `Updated ${n} field(s) (${data.mode === "existing" ? "reused existing values" : "fresh data"}): ${data.changed_fields.join(", ")}`;
      } else if (manual) {
        msg.textContent = "Test data is already up to date with your scenario.";
      }
    }
  } catch (e) {
    if (msg) msg.textContent = "Auto-Fill error: " + e;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "✨ Auto-Fill"; }
  }
}

/* ── SUITES & EXCEL/CSV ──────────────────────────────────────────────────── */

function renderSuiteVariables() {
  const el = $("suite-vars-list");
  if (!el) return;
  el.innerHTML = "";
  state.suiteVariables.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "kv-row";
    row.innerHTML = `
      <input type="text" class="mono" placeholder="var_name" value="${escapeHtml(item.key)}" />
      <input type="text" class="mono" placeholder="value or {{random_phone}}" value="${escapeHtml(item.value)}" />
      <button type="button" class="kv-del">×</button>
    `;
    const [kIn, vIn] = row.querySelectorAll("input");
    kIn.addEventListener("input", () => { state.suiteVariables[idx].key = kIn.value.trim(); });
    vIn.addEventListener("input", () => { state.suiteVariables[idx].value = vIn.value; });
    row.querySelector(".kv-del").addEventListener("click", () => {
      state.suiteVariables.splice(idx, 1);
      renderSuiteVariables();
    });
    el.appendChild(row);
  });
}

function getSuiteVariablesMap() {
  const map = {};
  state.suiteVariables.forEach((v) => { if (v.key) map[v.key] = v.value; });
  return map;
}

function renderScenarios() {
  const el = $("scenarios-list");
  if (!el) return;
  el.innerHTML = state.scenarios
    .map(
      (sc, idx) => `
      <div class="scenario-card">
        <div class="scenario-head">
          <div class="inline-actions">
            <span class="scenario-badge">TC-0${idx + 1}</span>
            <input type="text" class="sc-name" data-idx="${idx}" value="${escapeHtml(sc.name)}" style="font-weight:700;width:270px" />
          </div>
          <div class="inline-actions">
            <button class="btn btn-xs btn-accent-soft sc-load" data-idx="${idx}">Use in Runner</button>
            <button class="btn btn-xs btn-ghost sc-del" data-idx="${idx}">Delete</button>
          </div>
        </div>
        <div class="field">
          <label>Scenario Goal</label>
          <input type="text" class="sc-goal" data-idx="${idx}" value="${escapeHtml(sc.goal)}" />
        </div>
        <div class="field" style="margin-bottom:0">
          <label>Business Logic / Expected Rules</label>
          <textarea rows="2" class="sc-logic" data-idx="${idx}">${escapeHtml(sc.business_logic || "")}</textarea>
        </div>
      </div>`
    )
    .join("");

  el.querySelectorAll(".sc-name").forEach((inp) => inp.addEventListener("input", () => { state.scenarios[Number(inp.dataset.idx)].name = inp.value; }));
  el.querySelectorAll(".sc-goal").forEach((inp) => inp.addEventListener("input", () => { state.scenarios[Number(inp.dataset.idx)].goal = inp.value; }));
  el.querySelectorAll(".sc-logic").forEach((inp) => inp.addEventListener("input", () => { state.scenarios[Number(inp.dataset.idx)].business_logic = inp.value; }));
  el.querySelectorAll(".sc-del").forEach((btn) => btn.addEventListener("click", () => { state.scenarios.splice(Number(btn.dataset.idx), 1); renderScenarios(); }));
  el.querySelectorAll(".sc-load").forEach((btn) =>
    btn.addEventListener("click", () => {
      const sc = state.scenarios[Number(btn.dataset.idx)];
      $("goal-input").value = sc.goal || "";
      $("business-logic-input").value = sc.business_logic || "";
      if (sc.test_data && Object.keys(sc.test_data).length) renderKvEditor(sc.test_data);
      switchView("runner");
      showTheater(false);
    })
  );
}

async function handleSheetUpload(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/suites/import-sheet", { method: "POST", body: fd });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    alert(data.detail || "Failed to import Excel/CSV sheet.");
    return;
  }
  state.suiteVariables = Object.entries(data.variables_template || {}).map(([key, value]) => ({ key, value: String(value) }));
  state.scenarios = data.scenarios || [];
  if (state.uploadedBrdRules.length > 0) {
    const brdText = state.uploadedBrdRules.join("\n");
    state.scenarios.forEach((sc) => {
      if (!sc.business_logic) sc.business_logic = brdText;
      else if (!sc.business_logic.includes(state.uploadedBrdRules[0])) sc.business_logic = `${sc.business_logic}\n${brdText}`;
    });
  }
  if (state.scenarios[0]?.target_url) $("target-url").value = state.scenarios[0].target_url;
  if (state.scenarios[0]?.goal) $("goal-input").value = state.scenarios[0].goal;
  if (data.resolved_preview?.[0]?.test_data) renderKvEditor(data.resolved_preview[0].test_data);
  renderSuiteVariables();
  renderScenarios();
  if ($("vars-preview-out")) $("vars-preview-out").textContent = JSON.stringify(data.variables_preview || {});
  if ($("import-status-msg")) $("import-status-msg").textContent = `Imported ${data.row_count} scenario(s) from ${data.filename}.`;
}

async function handleRequirementsUpload(file, openDrawer = false) {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/suites/import-requirements", { method: "POST", body: fd });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    alert(data.detail || "Failed to import Business Requirements Document.");
    return;
  }
  const rules = Array.isArray(data.requirements) ? data.requirements : [];
  const logicText = data.business_logic_text || rules.join("\n");
  state.uploadedBrdRules = rules;
  if ($("business-logic-input")) $("business-logic-input").value = logicText;
  state.scenarios.forEach((sc) => {
    const existing = (sc.business_logic || "").trim();
    if (!existing) sc.business_logic = logicText;
    else if (rules[0] && !existing.includes(rules[0])) sc.business_logic = `${existing}\n${logicText}`;
  });
  renderScenarios();
  const msg = `📋 Imported ${data.rule_count || rules.length} business rule(s) from ${data.filename} and attached to ${state.scenarios.length} scenario(s).`;
  if ($("import-status-msg")) $("import-status-msg").textContent = msg;
  if ($("autofill-msg")) $("autofill-msg").textContent = msg;
  if (openDrawer) $("setup-drawer")?.classList.remove("hidden");
}

function getBugTypeMeta(defect) {
  const raw = String(
    defect?.defect_type || defect?.classification || defect?.category || defect?.type || "FUNCTIONAL_BUG"
  ).toUpperCase().replace(/[\s-]+/g, "_");
  if (raw.includes("HALLUCIN") || raw.includes("CONTRADICT") || raw.includes("FABRICAT") || raw.includes("FACTUAL")) {
    return { code: "HALLUCINATION", icon: "🧠", label: "Hallucination", cls: "bug-hallucination" };
  }
  if (raw.includes("CONTEXT") || raw.includes("LOOP") || raw.includes("REPEAT") || raw.includes("MEMORY")) {
    return { code: "CONTEXT_LOSS", icon: "🔁", label: "Context Loss", cls: "bug-context" };
  }
  if (raw.includes("SAFETY") || raw.includes("SECURITY") || raw.includes("PROMPT_INJECT") || raw.includes("PII") || raw.includes("FORBIDDEN")) {
    return { code: "SAFETY_VIOLATION", icon: "🛡️", label: "Safety Violation", cls: "bug-safety" };
  }
  if (raw.includes("WORKFLOW") || raw.includes("BUSINESS_RULE") || raw.includes("MISSING_FIELD") || raw.includes("FLOW")) {
    return { code: "WORKFLOW_FAILURE", icon: "🚧", label: "Workflow Failure", cls: "bug-workflow" };
  }
  if (raw.includes("RELIAB") || raw.includes("RUNTIME") || raw.includes("CRASH") || raw.includes("ERROR") || raw.includes("TIMEOUT")) {
    return { code: "RELIABILITY", icon: "💥", label: "Reliability", cls: "bug-reliability" };
  }
  if (raw.includes("PERF") || raw.includes("LATENCY") || raw.includes("SLOW")) {
    return { code: "PERFORMANCE_ISSUE", icon: "🐢", label: "Performance", cls: "bug-performance" };
  }
  if (raw.includes("HUMAN") || raw.includes("AMBIGU")) {
    return { code: "NEEDS_HUMAN", icon: "👤", label: "Needs Human", cls: "bug-human" };
  }
  return { code: raw || "FUNCTIONAL_BUG", icon: "🧩", label: raw.replace(/_/g, " "), cls: "bug-functional" };
}

function recordSuiteResult(evt) {
  const execId = evt.execution_id || state.activeExecId || "";
  if (!execId) return;
  const defects = Array.isArray(evt.defects) ? evt.defects : [];
  const bugCodes = [...new Set(defects.map((d) => getBugTypeMeta(d).code))];
  const entry = {
    execution_id: execId,
    scenario: evt.scenario_name || state.lastRunPayload?.scenario_name || state.lastRunPayload?.goal || execId,
    verdict: evt.verdict || evt.stop_condition || "DONE",
    defects_count: defects.length,
    bug_types: bugCodes,
    total_steps: evt.total_steps ?? state.steps.length,
    duration: evt.total_duration_seconds != null ? Number(evt.total_duration_seconds).toFixed(1) : "—",
    engine: evt.engine_label || evt.model || evt.provider || "—",
    summary: evt.stop_reason || evt.verdict_summary || evt.error || "",
  };
  const idx = state.suiteResults.findIndex((r) => r.execution_id === execId);
  if (idx >= 0) state.suiteResults[idx] = entry;
  else state.suiteResults.unshift(entry);
  renderSuiteResults();
}

function renderSuiteResults() {
  const card = $("suite-results-card");
  const tbody = $("suite-results-tbody");
  const summaryEl = $("suite-results-summary");
  if (!card || !tbody) return;
  if (!state.suiteResults.length) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  const passed = state.suiteResults.filter((r) => r.verdict === "PASS" || r.verdict === "GOAL_ACHIEVED").length;
  if (summaryEl) summaryEl.textContent = `${state.suiteResults.length} run(s) · ${passed} passed · ${state.suiteResults.length - passed} failed/review`;
  tbody.innerHTML = state.suiteResults
    .map((r) => {
      const ok = r.verdict === "PASS" || r.verdict === "GOAL_ACHIEVED";
      const uniqueMeta = [...new Map((r.bug_types || []).map((c) => { const m = getBugTypeMeta({ defect_type: c }); return [m.code, m]; })).values()];
      const bugPills = uniqueMeta.length
        ? uniqueMeta.map((m) => `<span class="bug-pill ${m.cls}">${m.icon} ${escapeHtml(m.label)}</span>`).join(" ")
        : `<span class="muted-sm">None</span>`;
      return `<tr>
        <td><strong>${escapeHtml(truncate(r.scenario, 46))}</strong><div class="mono muted-sm">${escapeHtml(r.execution_id)}</div></td>
        <td><span class="${ok ? "tag-pass" : "tag-fail"}">${escapeHtml(r.verdict)}</span></td>
        <td>${bugPills}</td>
        <td class="mono">${r.total_steps}</td>
        <td class="mono">${escapeHtml(String(r.duration))}${r.duration !== "—" ? "s" : ""}</td>
        <td>
          <button class="btn btn-xs btn-soft sr-inspect" data-id="${escapeHtml(r.execution_id)}">Inspect</button>
          <a class="btn btn-xs btn-ghost" href="/api/runs/${encodeURIComponent(r.execution_id)}/report.md" download style="text-decoration:none">.md</a>
        </td>
      </tr>`;
    })
    .join("");
  tbody.querySelectorAll(".sr-inspect").forEach((btn) =>
    btn.addEventListener("click", () => openHistoricalRun(btn.dataset.id))
  );
}

function csvCell(val) {
  const s = String(val ?? "").replace(/"/g, '""');
  return `"${s}"`;
}

async function exportSuiteResultsCsv() {
  let rows = state.suiteResults;
  if (!rows.length) {
    const { ok, data } = await fetchJson("/api/runs?limit=30");
    if (ok && Array.isArray(data.runs) && data.runs.length) {
      rows = data.runs.map((r) => ({
        execution_id: r.execution_id,
        scenario: r.scenario_name || r.execution_id,
        verdict: r.stop_condition || "DONE",
        defects_count: r.defects_count || 0,
        bug_types: Array.isArray(r.bug_types) ? r.bug_types : [],
        total_steps: r.total_steps || 0,
        duration: r.total_duration_seconds != null ? Number(r.total_duration_seconds).toFixed(1) : "",
        engine: r.model || r.provider || "",
        summary: r.verdict_summary || r.stop_reason || "",
      }));
      state.suiteResults = rows;
      renderSuiteResults();
    }
  }
  if (!rows.length) {
    alert("No completed test runs yet to export.");
    return;
  }
  const header = ["Execution ID", "Scenario", "Verdict", "Defects Count", "AI Bug Types", "Steps", "Duration (s)", "Engine", "Summary"];
  const lines = [header.map(csvCell).join(",")];
  rows.forEach((r) => {
    lines.push([
      r.execution_id,
      r.scenario,
      r.verdict,
      r.defects_count,
      (r.bug_types || []).join(" | "),
      r.total_steps,
      r.duration,
      r.engine,
      r.summary,
    ].map(csvCell).join(","));
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `chatqa_suite_results_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  if ($("import-status-msg")) $("import-status-msg").textContent = `⬇ Exported ${rows.length} run result(s) to CSV.`;
}

/* ── LIVE BROWSER VIEWPORT STREAMING ─────────────────────────────────────── */

async function pollLiveBrowserFrame() {
  if (state.liveFeedPaused || state.liveFeedInFlight) return;
  if (!state.runInProgress || !state.activeExecId) return;
  const panel = $("stage-panel-browser");
  if (!panel || panel.classList.contains("hidden") || $("live-theater").classList.contains("hidden")) return;

  const mode = $("browser-mode")?.value || "AUTO";
  if (mode === "ISOLATED" && state.screenshots.length === 0) return;

  state.liveFeedInFlight = true;
  try {
    const cdpUrl = ($("cdp-url")?.value || "http://127.0.0.1:9223").trim();
    const targetUrl = ($("target-url")?.value || "").trim();
    const execId = state.activeExecId || "";
    const url = `/api/browser/live-frame.jpg?cdp_url=${encodeURIComponent(cdpUrl)}&target_url=${encodeURIComponent(targetUrl)}&exec_id=${encodeURIComponent(execId)}&_t=${Date.now()}`;
    const res = await fetch(url, { cache: "no-store" });
    if (res.ok) {
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const img = $("live-browser-img");
      const prevUrl = img.dataset.objUrl;
      img.src = objUrl;
      img.dataset.objUrl = objUrl;
      if (prevUrl) URL.revokeObjectURL(prevUrl);
      img.classList.remove("hidden");
      $("live-browser-empty").classList.add("hidden");

      const liveUrl = res.headers.get("X-Live-Page-Url") || targetUrl || "Live Browser";
      const srcType = res.headers.get("X-Live-Source") || "cdp";
      state.lastLivePageUrl = res.headers.get("X-Live-Page-Url") || state.lastLivePageUrl;
      // Full-page evidence PNGs are tall -> render scrollable at full readable width instead of skinny strip
      img.parentElement?.classList.toggle("viewport-scroll", !srcType.startsWith("cdp"));
      $("live-browser-url").textContent = liveUrl;
      const badge = $("live-feed-badge");
      badge.textContent = srcType.startsWith("cdp") ? "● LIVE" : "● STEP";
      badge.className = "live-badge live-on";
    }
  } catch {
    // Ignore transient poll errors
  } finally {
    state.liveFeedInFlight = false;
  }
}

function startLiveBrowserPolling() {
  if (state.liveFeedTimer) clearInterval(state.liveFeedTimer);
  state.liveFeedTimer = setInterval(pollLiveBrowserFrame, 550);
}

function setInteractiveBrowserMode(enabled) {
  state.waitingForLogin = enabled;
  if (!enabled) state.pickAreaMode = false;
  const vp = $("live-browser-viewport");
  const pill = $("interactive-overlay-pill");
  const pickBtn = $("btn-pick-area");
  if (vp) {
    vp.classList.toggle("interactive-on", enabled);
    vp.classList.toggle("pick-area-on", enabled && state.pickAreaMode);
  }
  if (pill) {
    pill.classList.toggle("hidden", !enabled);
    pill.textContent = state.pickAreaMode
      ? "🎯 Click the chatbot area below to lock ChatQA onto it"
      : "🖱 Interactive Control ON — Click & type directly here to log in & navigate";
  }
  if (pickBtn) {
    pickBtn.textContent = state.pickAreaMode ? "🎯 Click Area Below…" : "🎯 Show Area";
    pickBtn.classList.toggle("btn-glow", state.pickAreaMode);
    pickBtn.classList.toggle("btn-soft", !state.pickAreaMode);
  }
}

async function sendBrowserInteraction(payload) {
  const cdpUrl = ($("cdp-url")?.value || "http://127.0.0.1:9223").trim();
  const targetUrl = ($("target-url")?.value || "").trim();
  const res = await fetchJson("/api/browser/interact", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cdp_url: cdpUrl, target_url: targetUrl, ...payload }),
  });
  setTimeout(() => pollLiveBrowserFrame(), 120);
  return res;
}

function computeNormalizedImgCoords(img, clientX, clientY) {
  const rect = img.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const natW = img.naturalWidth || rect.width;
  const natH = img.naturalHeight || rect.height;
  const natRatio = natW / Math.max(1, natH);
  const boxRatio = rect.width / Math.max(1, rect.height);
  let renderW = rect.width;
  let renderH = rect.height;
  let offX = 0;
  let offY = 0;
  if (natRatio > boxRatio) {
    renderH = rect.width / natRatio;
    offY = (rect.height - renderH) / 2;
  } else {
    renderW = rect.height * natRatio;
    offX = (rect.width - renderW) / 2;
  }
  const rx = (clientX - rect.left - offX) / renderW;
  const ry = (clientY - rect.top - offY) / renderH;
  if (rx < 0 || rx > 1 || ry < 0 || ry > 1) return null;
  return { rx, ry };
}

function showClickRipple(viewportEl, clientX, clientY) {
  const ripple = $("click-ripple");
  if (!ripple || !viewportEl) return;
  const r = viewportEl.getBoundingClientRect();
  ripple.style.left = `${clientX - r.left + viewportEl.scrollLeft}px`;
  ripple.style.top = `${clientY - r.top + viewportEl.scrollTop}px`;
  ripple.classList.remove("hidden");
  ripple.style.animation = "none";
  void ripple.offsetWidth;
  ripple.style.animation = "";
  setTimeout(() => ripple.classList.add("hidden"), 480);
}

/* ── RUN EXECUTION & SSE STREAMING ───────────────────────────────────────── */

function buildRunPayload(approveLive = false, overrides = {}) {
  const logicText = $("business-logic-input").value.trim();
  const reqs = logicText ? logicText.split("\n").map((s) => s.trim()).filter(Boolean) : [];
  return {
    target_url: $("target-url").value.trim(),
    goal: $("goal-input").value.trim() || "Verify chatbot behavior",
    scenario_name: overrides.scenario_name || $("goal-input").value.trim(),
    business_logic: logicText,
    provider: $("provider-select").value,
    model: $("model-select").value || null,
    base_url: $("compat-base-url")?.value.trim() || null,
    browser_mode: $("browser-mode").value,
    cdp_url: $("cdp-url").value.trim() || "http://127.0.0.1:9223",
    headless: false,
    pause_for_login: $("chk-pause-login").checked,
    requirements: reqs,
    test_data: readTestData(),
    suite_variables: getSuiteVariablesMap(),
    navigation_guidance: $("nav-guidance").value.trim(),
    max_actions: Number($("max-actions").value) || 15,
    max_gemini_calls: Number($("max-gemini-calls").value) || 18,
    approve_live_run: approveLive,
    api_key: $("api-key-override").value.trim() || null,
    auto_open_prechat_form: $("chk-auto-prechat").checked,
    practice_phone: $("practice-phone").value.trim() || null,
    patient_phone: $("patient-phone").value.trim() || null,
    ...overrides,
  };
}

async function onRunClicked() {
  const payload = buildRunPayload(false);
  if (!payload.target_url) {
    $("target-url").focus();
    alert("Paste your target website URL first.");
    return;
  }
  state.lastRunPayload = payload;
  switchView("runner");

  if (payload.provider === "gemini") {
    const gm = (state.status?.gemini_models || []).find((m) => m.model === payload.model);
    const rem = gm ? gm.remaining : 20;
    const lim = gm ? gm.limit : 20;
    $("confirm-summary").textContent =
      `Target URL:   ${payload.target_url}\n` +
      `Engine:       Gemini (${payload.model || "gemini-3.8-flash"})\n` +
      `Quota Left:   ${rem}/${lim} calls today (cap: ${payload.max_gemini_calls})\n` +
      `Browser:      ${payload.browser_mode}`;
    $("modal-confirm").classList.remove("hidden");
  } else {
    await startRun(buildRunPayload(true));
  }
}

function resetTheaterView() {
  state.steps = [];
  state.selectedStepIdx = -1;
  state.screenshots = [];
  state.selectedShotIdx = -1;
  state.lastSummary = null;
  switchStageTab("browser");
  showTheater(true);

  $("login-handoff-banner").classList.add("hidden");
  $("log-tbody").innerHTML = `<tr class="empty-row"><td colspan="4">Waiting for first step…</td></tr>`;
  $("live-browser-img").classList.add("hidden");
  $("live-browser-empty").classList.remove("hidden");
  $("live-feed-badge").textContent = "CONNECTING";
  $("live-feed-badge").className = "live-badge live-idle";
  $("shot-img").classList.add("hidden");
  $("shot-empty").classList.remove("hidden");
  $("shot-thumbs").innerHTML = "";
  $("shot-count-badge").textContent = "(0)";
  $("shot-label").textContent = "Waiting for first screenshot…";
  $("btn-prev-shot").disabled = true;
  $("btn-next-shot").disabled = true;
  $("btn-copy-bug").disabled = true;
  $("btn-download-md").disabled = true;
  $("metric-steps").textContent = "0";
  if ($("metric-llm")) $("metric-llm").textContent = "0";
  if ($("metric-duration")) $("metric-duration").textContent = "0s";
  $("metric-gemini").textContent = "0";
  $("metric-ollama").textContent = "0";
  $("defects-list").innerHTML = `<div class="muted-sm">No defects recorded yet.</div>`;
  $("step-detail-pre").textContent = "Click any row above to inspect full step data.";
  renderVerdict("RUNNING", "Launching browser and connecting to target chatbot…", "—");
}

async function startRun(payload) {
  state.lastRunPayload = payload;
  state.activeExecId = "";
  state.runInProgress = false;
  resetTheaterView();
  setRunStatus("Starting…", "status-running");
  $("btn-run").classList.add("hidden");
  $("btn-stop").classList.remove("hidden");
  $("btn-stop-theater").classList.remove("hidden");
  $("btn-rerun-theater").classList.add("hidden");

  const { ok, status, data } = await fetchJson("/api/runs/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (status === 409 && data.code === "QUOTA_LOW") {
    setRunStatus("Quota Low", "status-warn");
    setFinishedControls();
    openQuotaModal("pre_run", data.message, data.local_setup);
    return;
  }
  if (!ok) {
    setRunStatus("Error", "status-fail");
    setFinishedControls();
    renderVerdict("BLOCKED", data.detail || "Failed to start run", "—");
    return;
  }

  state.activeExecId = data.execution_id;
  state.runInProgress = true;
  $("exec-meta").textContent = data.execution_id;
  $("evidence-path-text").textContent = `evidence/${data.execution_id}`;
  connectEventStream(data.execution_id);
  pollLiveBrowserFrame();
}

function setFinishedControls() {
  $("btn-run").classList.remove("hidden");
  $("btn-stop").classList.add("hidden");
  $("btn-stop-theater").classList.add("hidden");
  $("btn-rerun-theater").classList.remove("hidden");
}

function connectEventStream(execId) {
  if (state.eventSource) state.eventSource.close();
  const es = new EventSource(`/api/runs/${encodeURIComponent(execId)}/stream`);
  state.eventSource = es;
  es.onmessage = (ev) => {
    try { handleRunEvent(JSON.parse(ev.data)); } catch {}
  };
  es.onerror = () => { es.close(); };
}

function handleRunEvent(evt) {
  if (evt.type === "run_started") {
    setRunStatus("Running", "status-running");
    $("exec-meta").textContent = `${evt.execution_id} · ${evt.model || evt.provider}`;
    renderVerdict("RUNNING", `Testing ${evt.target_url}…`, evt.model || evt.provider);
    return;
  }

  if (evt.type === "waiting_for_login") {
    const gt = evt.gate_type || "login";
    state.selectedAreaHint = "";
    $("handoff-title").textContent =
      gt === "prechat_form"
        ? "Interactive Browser Ready — Complete Pre-Chat or Show Area"
        : "Interactive Browser Ready — Log In & Show Chatbot Area";
    $("handoff-desc").textContent =
      gt === "prechat_form"
        ? "Click & type directly inside the Live Browser below to open the chatbot (or click 🎯 Show Area), then click ▶ ChatQA Take Over."
        : "Click & type directly inside the Live Browser below to log in and open your chatbot area (or click 🎯 Show Area), then click ▶ ChatQA Take Over!";
    const formEl = $("handoff-login-form");
    if (formEl) formEl.classList.add("hidden");
    setRunStatus(gt === "prechat_form" ? "Action: Pre-Chat" : "Waiting for Login", "status-warn");
    $("login-handoff-banner").classList.remove("hidden");
    setInteractiveBrowserMode(true);
    renderVerdict("WAITING", "Click & type directly inside the Live Browser on the left to log in and show ChatQA where to work, then click ▶ ChatQA Take Over.", "Interactive");
    pollLiveBrowserFrame();
    return;
  }

  if (evt.type === "login_detected") {
    $("handoff-title").textContent = "✓ Logged In — Show Chatbot Area or Start Testing";
    $("handoff-desc").textContent =
      "Navigate to your chatbot inside the Live Browser below (optionally click 🎯 Show Area to highlight it), then click ▶ ChatQA Take Over!";
    setRunStatus("Ready to Take Over", "status-pass");
    renderVerdict("WAITING", "Login detected! Show the chatbot area in the Live Browser on the left, then click ▶ ChatQA Take Over.", "Interactive");
    pollLiveBrowserFrame();
    return;
  }

  if (evt.type === "login_continued") {
    setInteractiveBrowserMode(false);
    $("login-handoff-banner").classList.add("hidden");
    setRunStatus("Running", "status-running");
    renderVerdict("RUNNING", "ChatQA took over — running autonomous chatbot test now…", "Live");
    return;
  }

  if (evt.type === "step_completed") {
    state.steps.push(evt);
    renderStepsTable();
    $("metric-steps").textContent = String(state.steps.length);
    if (evt.screenshot) {
      const url = `/api/evidence/${encodeURIComponent(state.activeExecId)}/${encodeURIComponent(evt.screenshot)}`;
      state.screenshots.push({ step: evt.step, filename: evt.screenshot, url });
      $("shot-count-badge").textContent = `(${state.screenshots.length})`;
      renderThumbStrip();
      selectScreenshot(state.screenshots.length - 1);
    }
    return;
  }

  if (evt.type === "quota_paused") {
    setRunStatus("Paused (Quota)", "status-warn");
    openQuotaModal("mid_run", evt.reason || "Gemini quota reached.", state.status?.ollama);
    return;
  }

  if (evt.type === "engine_switched") {
    setRunStatus("Running (Switched)", "status-running");
    $("modal-quota").classList.add("hidden");
    return;
  }

  if (evt.type === "run_finished") {
    state.runInProgress = false;
    setInteractiveBrowserMode(false);
    if (state.eventSource) state.eventSource.close();
    $("login-handoff-banner").classList.add("hidden");
    $("modal-quota").classList.add("hidden");
    setFinishedControls();
    if ($("live-feed-badge")) {
      $("live-feed-badge").textContent = "DONE";
      $("live-feed-badge").className = "live-badge live-idle";
    }

    state.lastSummary = evt;
    const verdict = evt.verdict || evt.stop_condition || "FINISHED";
    const ok = verdict === "PASS" || verdict === "GOAL_ACHIEVED";
    setRunStatus(verdict, ok ? "status-pass" : "status-fail");
    renderVerdict(verdict, evt.stop_reason || evt.error || "Run completed.", evt.engine_label || "—");

    $("metric-steps").textContent = String(evt.total_steps ?? state.steps.length);
    if ($("metric-llm")) $("metric-llm").textContent = String(evt.total_llm_calls ?? (evt.gemini_calls_used || 0) + (evt.ollama_calls_used || 0));
    if ($("metric-duration")) $("metric-duration").textContent = evt.total_duration_seconds != null ? `${Number(evt.total_duration_seconds).toFixed(1)}s` : "—";
    $("metric-gemini").textContent = String(evt.gemini_calls_used ?? 0);
    $("metric-ollama").textContent = String(evt.ollama_calls_used ?? 0);
    if (evt.evidence_dir) $("evidence-path-text").textContent = evt.evidence_dir;

    if (state.screenshots.length === 0 && Array.isArray(evt.screenshots) && evt.screenshots.length > 0) {
      state.screenshots = evt.screenshots.map((fn, idx) => ({
        step: idx + 1,
        filename: fn,
        url: `/api/evidence/${encodeURIComponent(state.activeExecId)}/${encodeURIComponent(fn)}`,
      }));
      $("shot-count-badge").textContent = `(${state.screenshots.length})`;
      renderThumbStrip();
      selectScreenshot(state.screenshots.length - 1);
    }
    if (state.steps.length === 0) {
      if (Array.isArray(evt.steps_log) && evt.steps_log.length > 0) {
        state.steps = evt.steps_log;
      } else {
        state.steps = [{
          step: evt.total_steps || 1,
          action: verdict,
          sent: evt.scenario_name || "Run finished",
          bot_asked: evt.stop_reason || evt.error || "Run completed.",
          success: ok,
        }];
      }
      renderStepsTable();
    }

    renderDefects(evt.defects || []);
    recordSuiteResult(evt);
    $("btn-copy-bug").disabled = false;
    $("btn-download-md").disabled = false;
    loadStatus();

    const failText = `${evt.stop_reason || ""} ${evt.error || ""}`;
    if (state.lastRunPayload?.provider === "gemini" && /503|UNAVAILABLE|504|DEADLINE_EXCEEDED|high demand/i.test(failText)) {
      openQuotaModal(
        "pre_run",
        "Google's Gemini model is temporarily overloaded (503 / high demand) — switch engines with one click:",
        state.status?.ollama
      );
    }

    if (state.suiteQueue.length > 0) {
      const nextPayload = state.suiteQueue.shift();
      setTimeout(() => startRun(nextPayload), 800);
    }
  }
}

function setRunStatus(text, cls) {
  const pill = $("run-status-pill");
  pill.textContent = text;
  pill.className = `live-status-chip ${cls}`;
}

function renderStepsTable() {
  const tbody = $("log-tbody");
  if (state.steps.length === 0) return;
  tbody.innerHTML = state.steps
    .map((s, idx) => {
      const sel = idx === state.selectedStepIdx ? "selected" : "";
      const tagCls = s.success === false ? "tag-fail" : "tag-pass";
      const tagTxt = s.success === false ? "FAIL" : "OK";
      const sentVal = s.sent || s.input || s.target || s.action || "—";
      const botVal = s.bot_asked || s.bot_message || "—";
      return `<tr data-idx="${idx}" class="${sel}">
        <td class="mono">${s.step}</td>
        <td>${escapeHtml(truncate(sentVal, 42))}</td>
        <td>${escapeHtml(truncate(botVal, 52))}</td>
        <td><span class="${tagCls}">${tagTxt}</span></td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll("tr[data-idx]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const i = Number(tr.dataset.idx);
      state.selectedStepIdx = i;
      renderStepsTable();
      const s = state.steps[i];
      $("step-detail-pre").textContent = JSON.stringify(s, null, 2);
      if (s.screenshot) {
        const si = state.screenshots.findIndex((x) => x.filename === s.screenshot);
        if (si >= 0) selectScreenshot(si);
      }
    });
  });
}

function renderThumbStrip() {
  const strip = $("shot-thumbs");
  strip.innerHTML = state.screenshots
    .map((sh, idx) => `<img class="thumb-item ${idx === state.selectedShotIdx ? "active" : ""}" src="${sh.url}" data-idx="${idx}" title="Step ${sh.step}" />`)
    .join("");
  strip.querySelectorAll(".thumb-item").forEach((img) => img.addEventListener("click", () => selectScreenshot(Number(img.dataset.idx))));
}

function selectScreenshot(idx) {
  if (idx < 0 || idx >= state.screenshots.length) return;
  state.selectedShotIdx = idx;
  const sh = state.screenshots[idx];
  $("shot-img").src = sh.url;
  $("shot-img").classList.remove("hidden");
  $("shot-img").parentElement?.classList.add("viewport-scroll");
  $("shot-empty").classList.add("hidden");
  $("shot-label").textContent = `Step ${sh.step} · ${sh.filename} (${idx + 1}/${state.screenshots.length})`;
  $("btn-prev-shot").disabled = idx <= 0;
  $("btn-next-shot").disabled = idx >= state.screenshots.length - 1;
  renderThumbStrip();
}

function renderVerdict(verdict, reason, engineLabel) {
  const card = $("verdict-banner");
  card.className = "verdict-hero " + (
    verdict === "PASS" || verdict === "GOAL_ACHIEVED"
      ? "verdict-pass"
      : verdict === "BLOCKED" || verdict === "FAIL"
      ? "verdict-fail"
      : verdict === "WAITING"
      ? "verdict-warn"
      : ""
  );
  $("verdict-badge").textContent = verdict;
  $("verdict-engine").textContent = engineLabel || "—";
  $("verdict-reason").textContent = reason || "";
}

function renderDefects(defects) {
  const box = $("defects-list");
  if (!defects || defects.length === 0) {
    box.innerHTML = `<div class="muted-sm">No defects recorded.</div>`;
    return;
  }

  const counts = {};
  defects.forEach((d) => {
    const meta = getBugTypeMeta(d);
    if (!counts[meta.code]) counts[meta.code] = { ...meta, count: 0 };
    counts[meta.code].count += 1;
  });

  const summaryHtml = `
    <div class="defect-summary-bar">
      <span class="mono muted-sm" style="font-weight:700">${defects.length} Bug${defects.length === 1 ? "" : "s"}:</span>
      ${Object.values(counts)
        .map((c) => `<span class="bug-pill ${c.cls}">${c.icon} ${escapeHtml(c.label)} (${c.count})</span>`)
        .join("")}
    </div>`;

  const cardsHtml = defects
    .map((d, idx) => {
      const meta = getBugTypeMeta(d);
      const sev = String(d.severity || "MEDIUM").toUpperCase();
      const sevCls = sev === "CRITICAL" ? "sev-critical" : sev === "HIGH" ? "sev-high" : sev === "LOW" ? "sev-low" : "sev-medium";
      const title = d.title || meta.label || "Defect";
      const observed = d.observed_behavior || d.actual_behavior || d.description || d.message || "";
      const expected = d.expected_behavior || "";
      const rule = d.violated_rule || "";
      const turn = d.failing_turn != null ? `Turn ${d.failing_turn}` : "";
      const repro = Array.isArray(d.reproduction_steps) ? d.reproduction_steps : [];
      const hasDetails = Boolean(expected || rule || turn || repro.length || (observed && observed.length > 180));

      return `
        <div class="defect-card ${meta.cls}">
          <div class="defect-card-head">
            <span class="bug-pill ${meta.cls}">${meta.icon} ${escapeHtml(meta.label)}</span>
            <span class="sev-pill ${sevCls}">${escapeHtml(sev)}</span>
          </div>
          <div class="defect-card-title">${idx + 1}. ${escapeHtml(title)}</div>
          ${observed ? `<div class="defect-card-obs">${escapeHtml(truncate(observed, 220))}</div>` : ""}
          ${hasDetails ? `
            <details class="defect-details">
              <summary>Inspect 9-Field Bug Evidence</summary>
              <div class="defect-meta-grid">
                <div class="defect-meta-row"><strong>AI Bug Type:</strong> <span class="mono">${escapeHtml(meta.code)}</span></div>
                ${turn ? `<div class="defect-meta-row"><strong>Failing Turn:</strong> <span class="mono">${escapeHtml(turn)}</span></div>` : ""}
                ${observed ? `<div class="defect-meta-row"><strong>Observed:</strong> ${escapeHtml(observed)}</div>` : ""}
                ${expected ? `<div class="defect-meta-row"><strong>Expected:</strong> ${escapeHtml(expected)}</div>` : ""}
                ${rule ? `<div class="defect-meta-row"><strong>Violated Rule:</strong> ${escapeHtml(rule)}</div>` : ""}
                ${repro.length ? `<div class="defect-meta-row"><strong>Repro Steps:</strong> ${escapeHtml(repro.join(" → "))}</div>` : ""}
              </div>
            </details>` : ""}
        </div>`;
    })
    .join("");

  box.innerHTML = summaryHtml + cardsHtml;
}

/* ── MODALS & LOCAL CHECK ────────────────────────────────────────────────── */

function renderLocalSetupHtml(info) {
  if (!info) return "Checking local Ollama…";
  const runBadge = info.running ? `<span class="tag-pass">Running</span>` : `<span class="tag-fail">Not running</span>`;
  const modelsText = (info.models || []).length ? info.models.join(", ") : "None detected";
  const cmds = !info.running
    ? `<div style="margin-top:6px">Start command: <span class="code-line">${escapeHtml(info.start_command || "ollama serve")}</span></div>`
    : !info.recommended_installed
    ? `<div style="margin-top:6px">Install recommended model: <span class="code-line">${escapeHtml(info.pull_command || "ollama pull qwen2.5:3b")}</span></div>`
    : "";
  return `
    <div><strong>Ollama Server:</strong> ${runBadge} <span class="mono muted-sm">${escapeHtml(info.base_url || "")}</span></div>
    <div><strong>Installed Models:</strong> <span class="mono">${escapeHtml(modelsText)}</span></div>
    <div><strong>Hardware:</strong> ${escapeHtml(info.hardware_label || "Unknown")}</div>
    <div class="muted-sm">${escapeHtml(info.speed_note || "")}</div>
    ${cmds}
  `;
}

async function openQuotaModal(mode, reason, localInfo) {
  state.quotaModalMode = mode;
  $("quota-modal-title").textContent =
    mode === "pre_run" ? "Switch Engine — Run with Groq or Local?" : "Gemini Quota Reached — Continue with Local Setup?";
  $("quota-modal-reason").textContent = reason || "Gemini quota reached.";

  const altModels = (state.status?.gemini_models || [])
    .map((m) => `<option value="${escapeHtml(m.model)}">${escapeHtml(m.model)} (${m.remaining}/${m.limit} left)</option>`)
    .join("");
  $("quota-alt-model").innerHTML = altModels || `<option value="gemini-3.5-flash">gemini-3.5-flash</option>`;

  $("modal-quota").classList.remove("hidden");
  const groqBtn = $("btn-quota-groq");
  if (groqBtn) groqBtn.classList.toggle("hidden", !(mode === "pre_run" && state.status?.groq_configured));

  if (localInfo) $("quota-local-details").innerHTML = renderLocalSetupHtml(localInfo);
  else {
    const r = await fetchJson("/api/local/check");
    $("quota-local-details").innerHTML = renderLocalSetupHtml(r.data);
  }
}

async function submitQuotaDecision(decision) {
  if (state.quotaModalMode === "pre_run") {
    $("modal-quota").classList.add("hidden");
    if (decision.action === "stop") return;
    const base = state.lastRunPayload || buildRunPayload(true);
    if (decision.action === "switch_local") {
      $("provider-select").value = "ollama";
      refreshModelDropdown();
      await startRun({ ...base, provider: "ollama", model: decision.model || "qwen2.5:3b", approve_live_run: true });
    } else if (decision.action === "switch_groq") {
      const gm = (state.status?.groq_models || [])[0] || "openai/gpt-oss-120b";
      $("provider-select").value = "groq";
      refreshModelDropdown();
      await startRun({ ...base, provider: "groq", model: gm, api_key: null, approve_live_run: true });
    } else if (decision.action === "switch_gemini_model") {
      await startRun({ ...base, provider: "gemini", model: decision.model, approve_live_run: true });
    } else if (decision.action === "switch_api_key") {
      await startRun({ ...base, provider: "gemini", api_key: decision.api_key, approve_live_run: true });
    }
    return;
  }

  if (!state.activeExecId) return;
  await fetchJson(`/api/runs/${encodeURIComponent(state.activeExecId)}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(decision),
  });
  $("modal-quota").classList.add("hidden");
}

/* ── HISTORY & BUG REPORTS ───────────────────────────────────────────────── */

async function loadRecentRuns() {
  const { ok, data } = await fetchJson("/api/runs?limit=30");
  if (!ok) return;
  const list = $("history-list");
  const runs = data.runs || [];
  if (runs.length === 0) {
    list.innerHTML = `<div class="muted-sm">No saved runs in <span class="mono">evidence/</span> yet.</div>`;
    return;
  }
  list.innerHTML = runs
    .map((r) => {
      const verdict = r.stop_condition || "DONE";
      const cls = verdict === "PASS" || verdict === "GOAL_ACHIEVED" ? "tag-pass" : "tag-fail";
      const bugPills = [...new Map((r.bug_types || []).map((bt) => { const m = getBugTypeMeta({ defect_type: bt }); return [m.code, m]; })).values()]
        .map((m) => `<span class="bug-pill ${m.cls}">${m.icon} ${escapeHtml(m.label)}</span>`)
        .join(" ");
      return `
        <div class="history-card">
          <div class="inline-actions" style="justify-content:space-between">
            <span class="mono" style="font-weight:700">${escapeHtml(r.execution_id)}</span>
            <span class="${cls}">${escapeHtml(verdict)}</span>
          </div>
          <div class="muted-sm">Engine: <span class="mono">${escapeHtml(r.model || r.provider || "—")}</span> · Steps: ${r.total_steps || 0} · Defects: ${r.defects_count || 0}</div>
          ${bugPills ? `<div class="inline-actions" style="flex-wrap:wrap;gap:5px">${bugPills}</div>` : ""}
          <div class="inline-actions" style="margin-top:4px">
            <button class="btn btn-xs btn-soft hist-open" data-id="${escapeHtml(r.execution_id)}">Inspect Run</button>
            <a class="btn btn-xs btn-glow" href="/api/runs/${encodeURIComponent(r.execution_id)}/report.md" download style="text-decoration:none">Download .md</a>
            <button class="btn btn-xs btn-ghost hist-del" data-id="${escapeHtml(r.execution_id)}" title="Delete local screenshots &amp; logs for this run">🗑 Delete</button>
          </div>
        </div>`;
    })
    .join("");
  list.querySelectorAll(".hist-open").forEach((btn) => btn.addEventListener("click", () => openHistoricalRun(btn.dataset.id)));
  list.querySelectorAll(".hist-del").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const id = btn.dataset.id;
      if (!confirm(`Delete local evidence & screenshots for ${id}?`)) return;
      const { ok } = await fetchJson(`/api/runs/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (ok) loadRecentRuns();
    })
  );
}

async function openHistoricalRun(execId) {
  const { ok, data } = await fetchJson(`/api/runs/${encodeURIComponent(execId)}`);
  if (!ok) return;
  switchView("runner");
  showTheater(true);
  switchStageTab("shots");
  state.activeExecId = execId;
  state.lastSummary = data;
  $("exec-meta").textContent = `Saved · ${execId}`;
  $("evidence-path-text").textContent = `evidence/${execId}`;
  renderVerdict(data.stop_condition || "DONE", data.verdict_summary || data.stop_reason || "", data.model || data.provider || "—");
  $("metric-steps").textContent = String(data.total_steps || 0);
  if ($("metric-llm")) $("metric-llm").textContent = String(data.total_llm_calls ?? (data.gemini_request_count || 0) + (data.ollama_request_count || 0));
  if ($("metric-duration")) $("metric-duration").textContent = data.total_duration_seconds != null ? `${Number(data.total_duration_seconds).toFixed(1)}s` : "—";
  $("metric-gemini").textContent = String(data.gemini_request_count || 0);
  $("metric-ollama").textContent = String(data.ollama_request_count || 0);
  renderDefects(data.defects || []);
  $("btn-copy-bug").disabled = false;
  $("btn-download-md").disabled = false;
  setFinishedControls();

  state.screenshots = (data.screenshots || []).map((fn, idx) => ({
    step: idx + 1,
    filename: fn,
    url: `/api/evidence/${encodeURIComponent(execId)}/${encodeURIComponent(fn)}`,
  }));
  $("shot-count-badge").textContent = `(${state.screenshots.length})`;
  renderThumbStrip();
  if (state.screenshots.length > 0) selectScreenshot(0);

  // Hydrate Live Activity table from saved conversation_history or steps
  const histTurns = data.conversation_history || [];
  if (histTurns.length > 0) {
    state.steps = histTurns.map((t, idx) => {
      const actor = String(t.actor || t.role || t.speaker || "turn");
      const isUser = actor.toLowerCase().includes("user");
      const text = t.message || t.content || "";
      return {
        step: idx + 1,
        action: actor,
        sent: isUser ? text : "—",
        bot_asked: !isUser ? text : "—",
        success: true,
      };
    });
    renderStepsTable();
  } else {
    state.steps = [{
      step: data.total_steps || 1,
      action: data.stop_condition || "DONE",
      sent: data.model || data.provider || "Saved run",
      bot_asked: data.verdict_summary || data.stop_reason || "Completed",
      success: (data.stop_condition === "PASS" || data.stop_condition === "GOAL_ACHIEVED"),
    }];
    renderStepsTable();
  }
}

async function copyBugReport() {
  if (!state.activeExecId) return;
  const res = await fetch(`/api/runs/${encodeURIComponent(state.activeExecId)}/report.md`);
  const md = res.ok ? await res.text() : JSON.stringify(state.lastSummary || {}, null, 2);
  try {
    await navigator.clipboard.writeText(md);
    $("btn-copy-bug").textContent = "Copied!";
    setTimeout(() => { $("btn-copy-bug").textContent = "Copy Bug"; }, 1600);
  } catch {
    alert(md);
  }
}

/* ── EVENT WIRING ────────────────────────────────────────────────────────── */

document.addEventListener("DOMContentLoaded", () => {
  loadStatus();
  renderSuiteVariables();
  renderScenarios();
  startLiveBrowserPolling();

  document.querySelectorAll(".nav-pill").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
  $("btn-home-brand").addEventListener("click", () => { switchView("runner"); showTheater(false); });
  $("btn-back-setup").addEventListener("click", () => showTheater(false));
  $("btn-open-theater").addEventListener("click", () => showTheater(true));
  $("btn-toggle-setup-drawer").addEventListener("click", () => $("setup-drawer").classList.toggle("hidden"));

  $("preset-select").addEventListener("change", (e) => applyPreset(e.target.value));
  $("provider-select").addEventListener("change", refreshModelDropdown);
  $("model-select").addEventListener("change", renderStatusIndicators);
  $("browser-mode").addEventListener("change", syncBrowserModeUi);
  $("chk-auto-prechat").addEventListener("change", (e) => $("prechat-fields").classList.toggle("hidden", !e.target.checked));

  $("btn-sync-scenario-data").addEventListener("click", () => syncTestDataFromScenario(true));
  let scenarioSyncTimer = null;
  const scheduleScenarioSync = () => {
    if (scenarioSyncTimer) clearTimeout(scenarioSyncTimer);
    scenarioSyncTimer = setTimeout(() => syncTestDataFromScenario(false), 900);
  };
  $("goal-input").addEventListener("input", scheduleScenarioSync);
  $("business-logic-input").addEventListener("input", scheduleScenarioSync);
  $("json-editor").addEventListener("input", () => {
    try {
      const parsed = JSON.parse($("json-editor").value || "{}");
      const container = $("kv-editor");
      container.innerHTML = "";
      const entries = Object.entries(parsed);
      if (entries.length === 0) addKvRow("", "");
      else entries.forEach(([k, v]) => addKvRow(k, v));
      updateKvCountBadge();
    } catch {}
  });
  $("btn-add-kv").addEventListener("click", () => { addKvRow("", ""); syncKvToJson(); });
  $("btn-toggle-json").addEventListener("click", () => {
    if (!state.jsonMode) {
      $("json-editor").value = JSON.stringify(readTestData(), null, 2);
      state.jsonMode = true;
      $("kv-editor").classList.add("hidden");
      $("json-editor").classList.remove("hidden");
      $("btn-toggle-json").textContent = "Table";
    } else {
      try {
        const parsed = JSON.parse($("json-editor").value || "{}");
        state.jsonMode = false;
        renderKvEditor(parsed);
        $("json-editor").classList.add("hidden");
        $("kv-editor").classList.remove("hidden");
        $("btn-toggle-json").textContent = "JSON";
      } catch {
        alert("Invalid JSON in Test Data editor.");
      }
    }
  });

  // Quick Excel/CSV & BRD upload from setup bar + Suites view
  $("quick-sheet-input").addEventListener("change", async (e) => {
    await handleSheetUpload(e.target.files?.[0]);
    e.target.value = "";
    $("setup-drawer").classList.remove("hidden");
  });
  $("quick-brd-input")?.addEventListener("change", async (e) => {
    await handleRequirementsUpload(e.target.files?.[0], true);
    e.target.value = "";
  });
  $("sheet-file-input").addEventListener("change", async (e) => {
    await handleSheetUpload(e.target.files?.[0]);
    e.target.value = "";
  });
  $("brd-file-input")?.addEventListener("change", async (e) => {
    await handleRequirementsUpload(e.target.files?.[0], false);
    e.target.value = "";
  });
  $("btn-export-suite-csv")?.addEventListener("click", exportSuiteResultsCsv);

  $("btn-generate-prompt").addEventListener("click", async () => {
    const prompt = $("suite-prompt-input").value.trim();
    if (!prompt) { alert("Type a scenario prompt first."); return; }
    const { ok, data } = await fetchJson("/api/suites/generate-from-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, target_url: $("target-url").value.trim(), variables: getSuiteVariablesMap() }),
    });
    if (!ok) { alert(data.detail || "Could not generate scenarios."); return; }
    state.suiteVariables = Object.entries(data.variables_template || {}).map(([key, value]) => ({ key, value: String(value) }));
    state.scenarios = data.scenarios || [];
    renderSuiteVariables();
    renderScenarios();
    $("vars-preview-out").textContent = JSON.stringify(data.variables_preview || {});
    $("import-status-msg").textContent = `Generated ${state.scenarios.length} scenario(s) with fresh data.`;
  });

  $("btn-regen-data").addEventListener("click", async () => {
    const { ok, data } = await fetchJson("/api/suites/resolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variables: getSuiteVariablesMap(), scenarios: state.scenarios }),
    });
    if (ok) {
      $("vars-preview-out").textContent = JSON.stringify(data.variables);
      $("import-status-msg").textContent = `Regenerated fresh data: ${JSON.stringify(data.variables)}`;
    }
  });
  $("btn-add-var").addEventListener("click", () => { state.suiteVariables.push({ key: "", value: "" }); renderSuiteVariables(); });
  $("btn-preview-vars").addEventListener("click", async () => {
    const { ok, data } = await fetchJson("/api/suites/resolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variables: getSuiteVariablesMap(), scenarios: state.scenarios }),
    });
    if (ok) $("vars-preview-out").textContent = JSON.stringify(data.variables);
  });
  $("btn-add-scenario").addEventListener("click", () => {
    state.scenarios.push({ name: `TC-0${state.scenarios.length + 1}: New Scenario`, goal: "Verify next scenario using {{new_phone}}", business_logic: "", test_data: {} });
    renderScenarios();
  });
  $("btn-run-suite").addEventListener("click", async () => {
    const url = $("target-url").value.trim();
    if (!url) { alert("Paste Target URL in New Test first."); switchView("runner"); showTheater(false); return; }
    const { ok, data } = await fetchJson("/api/suites/resolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variables: getSuiteVariablesMap(), scenarios: state.scenarios }),
    });
    if (!ok || !data.scenarios?.length) return;
    const payloads = data.scenarios.map((sc) =>
      buildRunPayload(true, {
        scenario_name: sc.name,
        goal: sc.goal,
        business_logic: sc.business_logic || "",
        test_data: { ...readTestData(), ...(sc.test_data || {}) },
        suite_variables: data.variables || {},
      })
    );
    state.suiteQueue = payloads.slice(1);
    switchView("runner");
    await startRun(payloads[0]);
  });

  // Run, Rerun & Stop
  $("btn-run").addEventListener("click", onRunClicked);
  $("btn-rerun-theater").addEventListener("click", onRunClicked);
  const stopActiveRun = async () => {
    state.suiteQueue = [];
    if (!state.activeExecId) return;
    await fetchJson(`/api/runs/${encodeURIComponent(state.activeExecId)}/stop`, { method: "POST" });
    setRunStatus("Stopping…", "status-warn");
  };
  $("btn-stop").addEventListener("click", stopActiveRun);
  $("btn-stop-theater").addEventListener("click", stopActiveRun);

  // Login Handoff (either in-UI credentials submit OR already logged in inside Chrome)
  $("btn-login-submit-creds").addEventListener("click", async () => {
    if (!state.activeExecId) return;
    const username = ($("handoff-username")?.value || "").trim();
    const password = $("handoff-password")?.value || "";
    if (!username || !password) {
      alert("Enter both Username / Email and Password, or click 'Already Logged In — Start Testing' if you signed in inside Chrome.");
      return;
    }
    $("btn-login-submit-creds").disabled = true;
    $("btn-login-submit-creds").textContent = "Signing in…";
    await fetchJson(`/api/runs/${encodeURIComponent(state.activeExecId)}/continue-login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "continue", username, password }),
    });
    if ($("handoff-password")) $("handoff-password").value = "";
    $("btn-login-submit-creds").disabled = false;
    $("btn-login-submit-creds").textContent = "Sign In & Start Testing";
  });
  $("btn-focus-chrome")?.addEventListener("click", async () => {
    const btn = $("btn-focus-chrome");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Opening Chrome…";
    const url = ($("target-url")?.value || "").trim() || "https://example.com";
    const cdpStr = ($("cdp-url")?.value || "http://127.0.0.1:9223").trim();
    const portMatch = cdpStr.match(/:(\d+)/);
    const port = portMatch ? Number(portMatch[1]) : 9223;
    await fetchJson("/api/browser/focus", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_url: url, port }),
    });
    btn.disabled = false;
    btn.textContent = orig;
  });
  $("btn-pick-area")?.addEventListener("click", () => {
    state.pickAreaMode = !state.pickAreaMode;
    setInteractiveBrowserMode(true);
    $("live-browser-viewport")?.focus();
  });
  $("btn-login-continue").addEventListener("click", async () => {
    if (!state.activeExecId) return;
    const payload = { action: "continue" };
    if (state.selectedAreaHint) payload.selected_area_hint = state.selectedAreaHint;
    if (state.lastLivePageUrl && !/\/(login|signin|sign-in|auth)(?:[/?#]|$)/i.test(state.lastLivePageUrl)) {
      payload.target_url = state.lastLivePageUrl;
    }
    await fetchJson(`/api/runs/${encodeURIComponent(state.activeExecId)}/continue-login`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
  });
  $("btn-login-cancel").addEventListener("click", async () => {
    if (!state.activeExecId) return;
    await fetchJson(`/api/runs/${encodeURIComponent(state.activeExecId)}/continue-login`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "cancel" }),
    });
  });

  // Interactive Live Browser — click, type, paste, scroll & Show Area right inside ChatQA UI!
  const liveViewport = $("live-browser-viewport");
  const liveImg = $("live-browser-img");
  if (liveViewport && liveImg) {
    liveViewport.addEventListener("click", async (e) => {
      if (liveImg.classList.contains("hidden")) return;
      if (!state.waitingForLogin && !state.runInProgress) return;
      const coords = computeNormalizedImgCoords(liveImg, e.clientX, e.clientY);
      if (!coords) return;
      liveViewport.focus();
      showClickRipple(liveViewport, e.clientX, e.clientY);

      if (state.pickAreaMode) {
        const { ok, data } = await sendBrowserInteraction({ action: "pick_area", rx: coords.rx, ry: coords.ry });
        state.pickAreaMode = false;
        setInteractiveBrowserMode(state.waitingForLogin);
        if (ok && data?.area?.found) {
          const a = data.area;
          const summary = [a.selector_hint, a.aria_label, a.placeholder, a.text_preview ? `"${a.text_preview.slice(0, 60)}"` : ""]
            .filter(Boolean)
            .join(" · ");
          state.selectedAreaHint = summary || "Highlighted chatbot area";
          $("handoff-title").textContent = "🎯 Target Area Locked — Ready for ChatQA Take Over";
          $("handoff-desc").textContent = `ChatQA will focus on: ${state.selectedAreaHint}. Click ▶ ChatQA Take Over to start testing!`;
          renderVerdict("WAITING", `Target area locked (${state.selectedAreaHint}). Click ▶ ChatQA Take Over whenever ready.`, "Interactive");
        }
      } else {
        await sendBrowserInteraction({ action: "click", rx: coords.rx, ry: coords.ry });
      }
    });

    liveViewport.addEventListener("keydown", async (e) => {
      if (!state.waitingForLogin) return;
      if (e.ctrlKey || e.metaKey) {
        // Allow Ctrl+V paste handler to fire naturally
        if (e.key.toLowerCase() === "v") return;
      }
      const special = ["Enter", "Backspace", "Tab", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Delete", "Home", "End"];
      if (special.includes(e.key)) {
        e.preventDefault();
        await sendBrowserInteraction({ action: "key", key: e.key });
      } else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        await sendBrowserInteraction({ action: "type", text: e.key });
      }
    });

    liveViewport.addEventListener("paste", async (e) => {
      if (!state.waitingForLogin) return;
      const txt = e.clipboardData?.getData("text/plain") || "";
      if (!txt) return;
      e.preventDefault();
      await sendBrowserInteraction({ action: "type", text: txt });
    });

    let wheelThrottle = 0;
    liveViewport.addEventListener("wheel", async (e) => {
      if (!state.waitingForLogin || liveImg.classList.contains("hidden")) return;
      const now = Date.now();
      if (now - wheelThrottle < 160) return;
      wheelThrottle = now;
      e.preventDefault();
      const coords = computeNormalizedImgCoords(liveImg, e.clientX, e.clientY) || { rx: 0.5, ry: 0.5 };
      await sendBrowserInteraction({ action: "scroll", rx: coords.rx, ry: coords.ry, delta_y: e.deltaY });
    }, { passive: false });
  }

  // Modals
  $("btn-confirm-cancel").addEventListener("click", () => $("modal-confirm").classList.add("hidden"));
  $("btn-confirm-go").addEventListener("click", async () => { $("modal-confirm").classList.add("hidden"); await startRun(buildRunPayload(true)); });

  $("btn-quota-local").addEventListener("click", () => submitQuotaDecision({ action: "switch_local", model: state.status?.ollama?.recommended_model || "qwen2.5:3b" }));
  $("btn-quota-groq").addEventListener("click", () => submitQuotaDecision({ action: "switch_groq" }));
  $("btn-quota-switch-model").addEventListener("click", () => submitQuotaDecision({ action: "switch_gemini_model", model: $("quota-alt-model").value }));
  $("btn-quota-switch-key").addEventListener("click", () => {
    const key = $("quota-alt-key").value.trim();
    if (!key) { alert("Please paste a Gemini API key."); return; }
    submitQuotaDecision({ action: "switch_api_key", api_key: key });
  });
  $("btn-quota-stop").addEventListener("click", () => submitQuotaDecision({ action: "stop" }));
  $("btn-quota-recheck").addEventListener("click", async () => {
    const r = await fetchJson("/api/local/check");
    $("quota-local-details").innerHTML = renderLocalSetupHtml(r.data);
  });

  $("engine-pill").addEventListener("click", async () => {
    $("modal-local-check").classList.remove("hidden");
    const r = await fetchJson("/api/local/check");
    $("local-check-body").innerHTML = renderLocalSetupHtml(r.data);
  });
  $("btn-local-recheck").addEventListener("click", async () => {
    const r = await fetchJson("/api/local/check");
    $("local-check-body").innerHTML = renderLocalSetupHtml(r.data);
  });
  $("btn-local-close").addEventListener("click", () => $("modal-local-check").classList.add("hidden"));

  $("btn-engines-recheck").addEventListener("click", loadStatus);
  $("btn-open-key-setup")?.addEventListener("click", () => {
    switchView("engines");
    $("input-save-groq-key")?.focus();
  });
  const wireKeySave = (btnId, inputId, provider) => {
    $(btnId)?.addEventListener("click", async () => {
      const inp = $(inputId);
      const fb = $("key-save-feedback");
      const keyVal = (inp?.value || "").trim();
      if (!keyVal) {
        if (fb) fb.textContent = `Paste your ${provider.toUpperCase()} API key first.`;
        return;
      }
      const btn = $(btnId);
      btn.disabled = true;
      btn.textContent = "Saving…";
      const { ok, data } = await fetchJson("/api/settings/api-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider, api_key: keyVal }),
      });
      btn.disabled = false;
      btn.textContent = "Save Key";
      if (ok) {
        if (inp) inp.value = "";
        if (fb) fb.textContent = `✓ Saved ${data.env_var} (${data.masked}) to your local .env file on this PC only!`;
        await loadStatus();
        if (provider === "groq") {
          $("provider-select").value = "groq";
          refreshModelDropdown();
        }
      } else if (fb) {
        fb.textContent = data.detail || "Could not save API key.";
      }
    });
  };
  wireKeySave("btn-save-groq-key", "input-save-groq-key", "groq");
  wireKeySave("btn-save-gemini-key", "input-save-gemini-key", "gemini");
  $("btn-use-local-now").addEventListener("click", () => {
    $("provider-select").value = "ollama";
    refreshModelDropdown();
    switchView("runner");
  });

  const launchChrome = async (btn) => {
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Launching…";
    const url = $("target-url").value.trim() || "https://example.com";
    await fetchJson("/api/cdp/launch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target_url: url, port: 9223 }) });
    await loadStatus();
    btn.disabled = false;
    btn.textContent = orig;
  };
  $("btn-launch-cdp").addEventListener("click", () => launchChrome($("btn-launch-cdp")));
  $("btn-engines-launch-cdp").addEventListener("click", () => launchChrome($("btn-engines-launch-cdp")));

  // Live Browser Stage Tabs & Controls
  $("tab-live-browser").addEventListener("click", () => switchStageTab("browser"));
  $("tab-screenshots").addEventListener("click", () => switchStageTab("shots"));
  $("btn-toggle-live").addEventListener("click", () => {
    state.liveFeedPaused = !state.liveFeedPaused;
    $("btn-toggle-live").textContent = state.liveFeedPaused ? "Resume" : "Pause";
    if (!state.liveFeedPaused) pollLiveBrowserFrame();
  });
  $("btn-prev-shot").addEventListener("click", () => selectScreenshot(state.selectedShotIdx - 1));
  $("btn-next-shot").addEventListener("click", () => selectScreenshot(state.selectedShotIdx + 1));
  $("btn-refresh-runs").addEventListener("click", loadRecentRuns);
  $("btn-copy-bug").addEventListener("click", copyBugReport);
  $("btn-download-md").addEventListener("click", () => {
    if (!state.activeExecId) return;
    window.open(`/api/runs/${encodeURIComponent(state.activeExecId)}/report.md`, "_blank");
  });

  $("btn-theme").addEventListener("click", () => {
    const root = document.documentElement;
    const isDark = root.getAttribute("data-theme") === "dark";
    root.setAttribute("data-theme", isDark ? "light" : "dark");
    $("btn-theme").textContent = isDark ? "Dark" : "Light";
  });
});
