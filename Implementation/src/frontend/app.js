"use strict";

const $ = (id) => document.getElementById(id);
const PARTS = ["CPU", "GPU", "RAM", "SSD", "HDD"];
const PART_NAMES = {CPU: "Processor", GPU: "Graphics card", RAM: "Memory", SSD: "Solid-state drive", HDD: "Hard drive"};
const CAPACITIES = {ram_gb: "Memory", vram_gb: "GPU memory", storage_gb: "Storage"};
const CHECKS = {socket: "CPU socket / BIOS", memory: "Memory compatibility", pcie: "PCIe / M.2 support", case_fit: "Case / physical fit", psu: "Power supply / cables", cooling: "Cooling capacity"};
const METRICS = {cpu_single: "CPU · Cinebench single", cpu_multi: "CPU · Cinebench multi", cpu_render: "CPU · Blender scene", gpu_compute: "GPU · Geekbench compute", gpu_render: "GPU · Blender scene", ram_read: "RAM · read", ram_write: "RAM · write", ram_latency: "RAM · latency", ssd_diskmark: "SSD · Disk Mark", hdd_diskmark: "HDD · Disk Mark"};
const PROFILE_TEXT = {balanced_compute: "CPU and GPU compute, equally weighted. Memory and storage capacity are prerequisites.", cpu_compute: "CPU single-thread and multi-thread performance. This is not a universal application score.", cpu_render: "CPU Cycles rendering for the selected Blender scene and software conditions.", gpu_render: "GPU Cycles rendering for the selected scene. Current model errors are high.", full_components_experimental: "An experimental index including RAM and SSD performance. These predictions have important limitations."};
const PROFILE_LABELS = {balanced_compute: "CPU + GPU compute", cpu_compute: "CPU processing", cpu_render: "CPU rendering", gpu_render: "GPU rendering", full_components_experimental: "All components (experimental)"};
const COUNTRY_LABELS = {ca: "Canada", us: "United States", jp: "Japan"};
const COUNTRY_CURRENCY = {ca: "CAD", us: "USD", jp: "JPY"};
const COMPATIBILITY_POLICY_LABELS = {exploratory: "Explore more builds", strict: "Require complete specifications"};
const state = {metadata: null, active: "GPU", features: {}, conditions: {}, available: {}, required: {ram_gb: 16, vram_gb: 0, storage_gb: 500}, compatibility: Object.fromEntries(Object.keys(CHECKS).map(k => [k, null])), selections: {}, example_only: false, profile: "balanced_compute"};
let pendingPrediction = false;
let buildRevision = 0;
let candidatePoolPlan = null;
let candidatePoolRequest = null;
let poolPollTimer = null;
let optimizationPollTimer = null;
let currentCandidatePoolId = null;
let recollectionStarting = false;
let refreshStarting = false;
let optimizeAfterRefresh = false;
let latestRefreshReport = null;
let commercialFallbackAvailable = false;
let refreshDiscovery = null;
let recommendationRevision = 0;
let activeOptimizationPool = null;
let collectionInProgress = false;
let currentRefreshButton = null;
let displayedResult = null;
let displayedResultPoolId = null;
let displayedResultRequest = null;
let workingRequest = null;
let activeJob = null;
let pendingCancellation = null;
let pendingStart = null;
let startingRequest = null;
const POLL_RETRY_DELAYS = [1500, 3000, 6000, 10000];
const POOL_ID_PATTERN = /^pool_[0-9]{8}_[0-9a-f]{16}$/;
const PIPELINE_STAGES = ["plan", "collect", "verify", "optimize", "recommend"];
const FLOW_PROGRESS = {plan: 8, collect: 30, verify: 52, optimize: 76, recommend: 100};
const FLOW_LABELS = {plan: "Planning the search", collect: "Collecting online parts", verify: "Checking compatibility", optimize: "Comparing complete builds", recommend: "Recommendations ready"};
let currentFlowStage = "plan";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function formatNumber(value, digits = 1) {
  return typeof value === "number" && Number.isFinite(value) ? value.toLocaleString(undefined, {maximumFractionDigits: digits}) : "—";
}
function money(value, currency) {
  return typeof value === "number" ? new Intl.NumberFormat(undefined, {style: "currency", currency: currency || "CAD"}).format(value) : "Price unavailable";
}
function safeLink(value) {
  try { const url = new URL(value); return ["https:", "http:"].includes(url.protocol) ? url.href : null; } catch { return null; }
}
async function api(action, params = {}, payload = null, options = {}) {
  const url = new URL("api.php", window.location.href);
  url.searchParams.set("action", action);
  Object.entries(params).forEach(([key, value]) => url.searchParams.set(key, value));
  const headers = {Accept: "application/json"};
  if (payload !== null) headers["Content-Type"] = "application/json";
  if (options.idempotencyKey) headers["Idempotency-Key"] = options.idempotencyKey;
  const timeoutMs = payload === null ? 10000 : 30000;
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  const settings = payload === null ? {headers} : {method: "POST", headers, body: JSON.stringify(payload)};
  if (controller) settings.signal = controller.signal;
  let timer;
  try {
    return await Promise.race([
      (async () => {
        const response = await fetch(url, settings);
        let data;
        try { data = await response.json(); } catch { throw new Error("The service returned an unreadable response."); }
        if (!response.ok) {
          const detail = Array.isArray(data.detail) ? data.detail.map(x => x.msg).join("; ") : data.detail;
          const error = new Error(data.error?.message || detail || "The request could not be completed.");
          error.httpStatus = response.status;
          throw error;
        }
        return data;
      })(),
      new Promise((resolve, reject) => {
        timer = setTimeout(() => {
          const error = new Error(payload === null
            ? "The service did not respond within 10 seconds. Checking can be retried without starting a new search."
            : "The request did not respond within 30 seconds. Its outcome may still be pending; resume the same request before starting another.");
          error.code = "REQUEST_TIMEOUT";
          reject(error);
          controller?.abort();
        }, timeoutMs);
      })
    ]);
  } finally {clearTimeout(timer);}
}
function notify(message, error = false) {
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
  $("notice").hidden = !message;
}
function renderFlowProgress(stage = currentFlowStage, stateName = "working", title = "", message = "", percent = null) {
  const box = $("flow-progress");
  if (!box) return;
  const safeStage = FLOW_PROGRESS[stage] !== undefined ? stage : "plan";
  const value = Number.isFinite(percent) ? Math.max(0, Math.min(100, percent)) : (stateName === "done" && safeStage === "recommend" ? 100 : FLOW_PROGRESS[safeStage]);
  const label = title || FLOW_LABELS[safeStage];
  box.hidden = false;
  box.className = `flow-progress ${stateName}`;
  box.setAttribute("aria-busy", String(stateName === "working"));
  $("flow-progress-title").textContent = label;
  $("flow-progress-percent").textContent = `${Math.round(value)}%`;
  $("flow-progress-message").textContent = message || "";
  const bar = $("flow-progress-bar");
  bar.style.width = `${value}%`;
  const track = bar.parentElement;
  track.setAttribute("aria-valuenow", String(Math.round(value)));
  track.setAttribute("aria-valuetext", `${Math.round(value)} percent, ${label}`);
}
function updateSearchProgress(title = "", message = "", stateName = "working") {
  const box = $("search-progress");
  if (!box) return;
  box.replaceChildren(); box.hidden = !title; box.className = `search-progress ${stateName}`;
  box.setAttribute("aria-busy", String(stateName === "working"));
  if (title) box.append(element("strong", "", title));
  if (message) box.append(element("p", "", message));
  if (title) renderFlowProgress(currentFlowStage, stateName, title, message);
  else { const flow = $("flow-progress"); if (flow) flow.hidden = true; }
}
function openSearchDetails() {
  const details = $("search-details");
  if (details) details.open = true;
}
function setPipelineStage(stage, stateName = "active") {
  const activeIndex = PIPELINE_STAGES.indexOf(stage);
  currentFlowStage = PIPELINE_STAGES.includes(stage) ? stage : currentFlowStage;
  PIPELINE_STAGES.forEach((name, index) => {
    const node = $(`pipeline-${name}`);
    node.className = index < activeIndex ? "done" : index === activeIndex ? stateName : "";
  });
  const flow = $("flow-progress");
  if (flow && !flow.hidden) renderFlowProgress(currentFlowStage, stateName);
}
function requestToken() {
  return globalThis.crypto?.randomUUID?.() || `request-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}
function savePendingStart() {
  try {if (pendingStart) sessionStorage.setItem("pc-pending-start", JSON.stringify(pendingStart)); else sessionStorage.removeItem("pc-pending-start");} catch {}
}
function rememberCancellation(job) {
  pendingCancellation = job;
  try {if (job) sessionStorage.setItem("pc-pending-cancellation", JSON.stringify(job)); else sessionStorage.removeItem("pc-pending-cancellation");} catch {}
}
function syncJobUrl() {
  const url = new URL(window.location.href);
  if (displayedResultPoolId) url.searchParams.set("pool", displayedResultPoolId); else url.searchParams.delete("pool");
  if (activeJob) {url.searchParams.set("job", activeJob.poolId); url.searchParams.set("stage", activeJob.stage);}
  else {url.searchParams.delete("job"); url.searchParams.delete("stage");}
  window.history.replaceState(null, "", url);
}
function restoreRequestControls(request) {
  if (!request) return;
  $("pool-budget").value = request.budget ?? "";
  $("pool-country").value = request.country || "ca";
  $("pool-location").value = request.location || "";
  $("pool-profile").value = request.profile || "balanced_compute";
  $("pool-condition").value = request.condition || "new";
  $("pool-compatibility-policy").value = request.compatibility_policy || "exploratory";
  const minimums = request.minimums || {};
  for (const [id, key] of [["pool-ram", "ram_gb"], ["pool-vram", "vram_gb"], ["pool-storage", "storage_gb"]]) $(id).value = minimums[key] ?? "";
  $("pool-currency").textContent = request.currency || COUNTRY_CURRENCY[request.country || "ca"];
}
function showResultContext(previous = false) {
  const note = $("displayed-result-context");
  if (!note) return;
  note.hidden = !displayedResult;
  if (!displayedResult) return;
  const request = displayedResultRequest || displayedResult;
  const profile = request.profile || displayedResult.profile || "balanced_compute";
  note.textContent = `${previous ? "Previous results" : "Results"} · budget ${money(request.budget, request.currency || displayedResult.currency)} · ${PROFILE_LABELS[profile] || profile}${previous ? ". Kept while your new search is checked." : ""}`;
  note.classList.toggle("previous-result", previous);
  $("optimization-results").hidden = false;
}
function lockRefreshButtons(locked) {
  document.querySelectorAll("button[data-information-refresh]").forEach(button => {button.disabled = locked; if (!locked) button.textContent = "Update prices and missing details";});
}
function beginActiveJob(poolId, stage, request = null) {
  currentCandidatePoolId = poolId;
  activeJob = {poolId, stage};
  if (request) workingRequest = request;
  $("pool-plan-button").disabled = true; $("pool-start").disabled = true;
  updateSearchProgress(stage === "optimization" ? "Comparing builds…" : "Finding parts…", "You can keep this page open while we check the available options.");
  lockRefreshButtons(true);
  showResultContext(Boolean(displayedResult));
  syncJobUrl();
}
function finishActiveJob() {
  activeJob = null; activeOptimizationPool = null; collectionInProgress = false;
  refreshStarting = false; recollectionStarting = false; currentRefreshButton = null;
  lockRefreshButtons(false);
  $("pool-optimize").disabled = false;
  $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
  syncJobUrl();
}
async function cancelPreviousJob() {
  if (startingRequest) await startingRequest.catch(() => {});
  if (!pendingCancellation) return;
  const job = pendingCancellation;
  if (!job.cancelKey) {job.cancelKey = requestToken(); rememberCancellation(job);}
  await api("pool_cancel", {pool_id: job.poolId}, {phase: job.stage}, {idempotencyKey: job.cancelKey});
  if (pendingCancellation === job) rememberCancellation(null);
}
async function startRequest(action, params, payload, request = null) {
  const signature = JSON.stringify([action, params, payload]);
  if (pendingStart && pendingStart.signature !== signature) {
    showPendingStartRecovery();
    throw new Error("The previous start request has not been confirmed. Resume that request before starting a different search.");
  }
  if (!pendingStart) pendingStart = {action, params, payload, request, signature, key: requestToken()};
  savePendingStart();
  const record = pendingStart;
  try {
    const result = await api(action, params, payload, {idempotencyKey: record.key});
    if (pendingStart === record) {pendingStart = null; savePendingStart(); $("pending-start-recovery")?.remove?.();}
    return result;
  } catch (error) {
    if (error.httpStatus && error.httpStatus < 500) {pendingStart = null; savePendingStart();}
    else showPendingStartRecovery();
    throw error;
  }
}
function showPendingStartRecovery() {
  if (!pendingStart) return;
  updateSearchProgress("Search needs confirmation", "The service may still be working. Resume the same request below to avoid a duplicate search.", "attention");
  openSearchDetails();
  $("pending-start-recovery")?.remove?.();
  const box = $("pool-status"); box.hidden = false;
  const recovery = element("div"); recovery.id = "pending-start-recovery";
  const button = element("button", "button secondary", "Resume last start request");
  button.type = "button";
  button.addEventListener("click", async () => {
    if (!pendingStart) return;
    const record = pendingStart; button.disabled = true;
    try {
      const job = await startRequest(record.action, record.params, record.payload, record.request);
      const stage = record.action === "pool_optimize" ? "optimization" : "collection";
      if (record.request) restoreRequestControls(record.request);
      beginActiveJob(job.pool_id || record.params.pool_id, stage, record.request);
      if (stage === "optimization") {activeOptimizationPool = activeJob.poolId; pollOptimization(activeJob.poolId);}
      else {collectionInProgress = true; optimizeAfterRefresh = record.action === "pool_refresh"; refreshStarting = optimizeAfterRefresh; pollCandidatePool(activeJob.poolId);}
    } catch (error) {notify(error.message, true); button.disabled = false;}
  });
  recovery.append(element("p", "", "The start response was lost. Resuming reuses its request ID to avoid starting duplicate work."), button);
  box.append(recovery);
}
function showPollingRecovery(poolId, stage, revision, error, failureCount) {
  if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
  const box = $("pool-status"); box.hidden = false;
  const delay = POLL_RETRY_DELAYS[failureCount];
  updateSearchProgress(delay !== undefined ? "Reconnecting…" : "Connection interrupted", delay !== undefined ? "Checking your existing search again. No new product search will start." : "Use Resume checking below. Your previous builds are still available.", "attention");
  openSearchDetails();
  box.replaceChildren(element("strong", "", "Checking the existing job"), element("p", "", error.message));
  const resume = () => stage === "optimization" ? pollOptimization(poolId, revision) : pollCandidatePool(poolId, revision);
  if (delay !== undefined) {
    box.append(element("small", "", `Connection interrupted. Retrying in ${delay / 1000} seconds; no new product search will start.`));
    const timer = setTimeout(() => stage === "optimization" ? pollOptimization(poolId, revision, failureCount + 1) : pollCandidatePool(poolId, revision, failureCount + 1), delay);
    if (stage === "optimization") optimizationPollTimer = timer; else poolPollTimer = timer;
  } else {
    const button = element("button", "button secondary", "Resume checking — no new search"); button.type = "button";
    button.addEventListener("click", () => {button.disabled = true; resume();});
    box.append(element("p", "", "The job may still be running. Existing recommendations remain available."), button);
  }
  showResultContext(Boolean(displayedResult));
}
function candidatePoolPayload() {
  const value = id => $(id).value.trim();
  const request = {budget: Number(value("pool-budget")), compatibility_policy: value("pool-compatibility-policy") || "exploratory", minimums: {}};
  if (value("pool-country")) request.country = value("pool-country");
  if (value("pool-location")) request.location = value("pool-location");
  if (value("pool-profile")) request.profile = value("pool-profile");
  if (value("pool-condition")) request.condition = value("pool-condition");
  for (const [id, key] of [["pool-ram", "ram_gb"], ["pool-vram", "vram_gb"], ["pool-storage", "storage_gb"]]) {
    if (value(id)) request.minimums[key] = Number(value(id));
  }
  return request;
}
function appendRefreshReport(container, report) {
  const scraper = report.scraper || {};
  const commercial = report.commercial_fallback || {};
  const calls = report.api_calls || {};
  const prices = Number(scraper.price_updates || 0);
  const fields = Number(scraper.fields_added || 0);
  const matched = Number(commercial.matched_products || 0);
  const reportedRows = Array.isArray(report.refresh_report) ? report.refresh_report : [];
  const verifiedStatuses = new Set(["CHECKED", "STOCK_UNKNOWN", "NEW_VERIFIED_OFFER", "SPECIFICATIONS_UPDATED"]);
  const identifiedStatuses = new Set([...verifiedStatuses, "VERIFIED_PRODUCT_NO_PRICE", "INDEPENDENT_SKU_FOUND"]);
  const productKey = row => `${row.component || ""}\u0000${row.candidate || ""}`;
  const verifiedProducts = new Set(reportedRows.filter(row => verifiedStatuses.has(row.status) || row.status === "VERIFIED_PRODUCT_NO_PRICE").map(productKey));
  const supersededStatuses = new Set(["NO_DIRECT_PRODUCT_URL", "IDENTITY_REQUIRED", "UNVERIFIED_SEARCH_LEAD", "INDEPENDENT_SKU_FOUND"]);
  const rows = reportedRows.filter(row => !(verifiedProducts.has(productKey(row)) && supersededStatuses.has(row.status)));
  const newCalls = Number(calls.provider_request_attempts || 0);
  const cacheHits = Number(calls.cache_hits || 0);
  container.append(
    element("strong", "", "What the last refresh found"),
    element("p", "", `${matched} identified product pages · ${prices} prices confirmed · ${fields} specifications added.`)
  );
  if (!prices && !fields) {
    container.append(element("p", "", "Review still needed: this refresh found no new verified prices or specifications to update the recommendation."));
    const requiresCart = reportedRows.some(row => row.price_unavailable_reason === "retailer_requires_cart" || /add.*cart|cart.*required/i.test(row.message || ""));
    container.append(element("small", "", requiresCart ? "A retailer requires adding the product to a cart to reveal its price. Use its seller link or choose another offer; repeating the same refresh may not help." : "Repeating this refresh can return the same saved responses. Review the identified seller pages or choose another candidate when a value remains unavailable."));
  }
  if (!newCalls && cacheHits) {
    container.append(element("small", "", "Product discovery reused saved provider responses. Product-page checks are listed separately."));
  }
  if (rows.length) {
    const details = element("details");
    details.append(element("summary", "", "Show refresh details"), element("p", "", `${newCalls} new provider requests · ${cacheHits} provider cache hits · ${scraper.attempts || 0} product-page checks.`));
    const list = element("ul", "pool-errors");
    rows.slice(0, 40).forEach(row => {
      const label = String(row.status || "unknown").replaceAll("_", " ").toLowerCase();
      const name = row.candidate ? ` — ${row.candidate}` : "";
      const discovered = row.discovered_title ? ` · ${row.discovered_title}${row.discovered_model ? ` (${row.discovered_model})` : ""}` : "";
      const item = element("li", "", `${row.component || "Product"}${name}: ${label} · ${row.message || "No further details."}${discovered}`);
      if (safeLink(row.source_url)) {
        const link = element("a", "product-link", identifiedStatuses.has(row.status) ? " View identified product ↗" : " View unverified search result ↗");
        link.href = safeLink(row.source_url); link.target = "_blank"; link.rel = "noopener noreferrer";
        item.append(link);
      }
      list.append(item);
    });
    details.append(list);
    if (rows.length > 40) details.append(element("small", "", `Showing 40 of ${rows.length} refresh details.`));
    container.append(details);
  } else {
    container.append(element("small", "", "No per-product details were reported by this refresh."));
  }
}
function renderPoolPlan(plan) {
  candidatePoolPlan = plan;
  const box = $("pool-plan"); box.replaceChildren(); box.hidden = false;
  const maximumCalls = plan.estimated_max_provider_calls ?? plan.estimated_max_serpapi_calls ?? 16;
  const local = plan.provider_mode === "local";
  box.append(
    element("strong", "", "Ready to search"),
    element("p", "request-summary", `Up to ${money(plan.request.budget, plan.request.currency)} · ${COUNTRY_LABELS[plan.request.country] || plan.request.country} · ${PROFILE_LABELS[plan.request.profile] || plan.request.profile}`),
    element("p", "", local ? "Uses saved parts. Product-page checks may use provider credits." : `Up to ${maximumCalls} provider requests. Paid credits may be used; cached results use no new request.`)
  );
  const details = element("details", "secondary-details");
  details.append(element("summary", "", "Search scope and API limits"),
    element("p", "", plan.call_explanation),
    element("p", "", `Includes ${plan.required_components.join(", ")}.`),
    element("p", "", plan.request.compatibility_policy === "strict" ? "Only builds with complete modeled compatibility specifications are eligible." : "Builds with missing compatibility details may appear with a review label. Known conflicts are excluded."),
    element("p", "", "Budget is a maximum, not a spending target. More budget may return the same builds when no stronger candidates are available."),
    element("p", "", plan.scope_note));
  box.append(details);
  updateSearchProgress();
  $("pool-currency").textContent = plan.request.currency;
  // The normal path is intentionally one-click: planCandidatePool starts the
  // bounded collection immediately after this preview is rendered. Keep the
  // old start control hidden; it remains available only to recovery code.
  $("pool-start").hidden = true; $("pool-start").textContent = "Resume search";
  setPipelineStage("collect");
}
function renderLiveActivity(data) {
  const activityPanel = $("live-activity");
  const currentActivity = $("live-current");
  currentActivity.replaceChildren();
  const activity = data.current_activity;
  activityPanel.hidden = !activity?.message;
  if (activity && activity.message) {
    const current = element("div", "activity-current");
    current.append(element("strong", "", ["QUEUED", "COLLECTING"].includes(data.status) ? "Live search activity" : "Last search activity"), element("p", "", activity.message));
    if (activity.component) current.append(element("small", "", `Component: ${activity.component}`));
    if (activity.query) current.append(element("small", "", `Search: ${activity.query}`));
    if (activity.result_count != null) current.append(element("small", "", `Listings returned: ${activity.result_count}`));
    if (activity.fields_added != null) current.append(element("small", "", `Specification fields added: ${activity.fields_added}`));
    if (Array.isArray(activity.fields) && activity.fields.length) current.append(element("small", "", `Fields: ${activity.fields.map(name => String(name).replaceAll("_", " ")).join(", ")}`));
    const link = safeLink(activity.url);
    if (link) {
      const source = element("a", "activity-source", "Open source page ↗");
      source.href = link; source.target = "_blank"; source.rel = "noopener noreferrer";
      current.append(source);
    }
    currentActivity.append(current);
  }
  const details = $("live-history");
  const list = $("live-history-list");
  list.replaceChildren();
  details.hidden = !(Array.isArray(data.activity_log) && data.activity_log.length > 1);
  if (!details.hidden) data.activity_log.slice(-8).reverse().forEach(row => {
    const item = element("li", "", row.message || row.kind || "Activity");
    if (row.query) item.append(element("small", "", ` · ${row.query}`));
    const link = safeLink(row.url);
    if (link) {
      const source = element("a", "activity-source", " page");
      source.href = link; source.target = "_blank"; source.rel = "noopener noreferrer";
      item.append(source);
    }
    list.append(item);
  });
}
function renderPoolStatus(data) {
  const box = $("pool-status"); box.replaceChildren(); box.hidden = false;
  const progress = data.progress || {completed_searches: 0, total_searches: 0};
  const calls = data.api_calls || {};
  const attempts = calls.provider_request_attempts ?? Math.max(0, (calls.completed_search_requests || 0) - (calls.cache_hits || 0));
  const successful = calls.successful_new_calls ?? Math.max(0, attempts - (data.errors?.length || 0));
  const failed = calls.failed_provider_calls ?? (data.errors?.length || 0);
  const maximumCalls = calls.estimated_max_provider_calls ?? calls.estimated_max_serpapi_calls ?? 16;
  const providerName = data.provider_name || "Candidate provider";
  const local = data.provider_mode === "local";
  if (["QUEUED", "COLLECTING"].includes(data.status)) {
    updateSearchProgress(data.refresh_only ? "Updating build information…" : "Finding parts…", "Prices and specifications are being checked. Available builds will appear automatically.");
  } else if (["COLLECTED", "PARTIAL"].includes(data.status)) {
    if (data.ea_readiness?.ready) updateSearchProgress("Parts found", "Next, we compare builds within your budget.");
    else updateSearchProgress("More information needed", `Not enough usable parts${data.ea_readiness?.missing_components?.length ? `: ${data.ea_readiness.missing_components.join(", ")}` : ""}. See Search details below.`, "attention");
  }
  if (["QUEUED", "COLLECTING"].includes(data.status)) {
    const stage = data.stage || (progress.total_searches > 0 ? "searches" : "starting");
    const detail = data.stage_progress || {};
    const total = Math.max(1, Number(detail.total ?? progress.total_searches ?? 1));
    const completed = Math.max(0, Math.min(Number(detail.completed ?? progress.completed_searches ?? 0), total));
    const ratio = completed / total;
    const ranges = {
      searches: [8, 22, "collect"],
      fallback_searches: [30, 8, "collect"],
      specifications: [38, 14, "verify"],
      starting: [5, 3, "plan"]
    };
    const [base, span, flowStage] = ranges[stage] || ranges.searches;
    const label = detail.label || (data.refresh_only ? "Updating online parts" : "Collecting online parts");
    const message = detail.total ? `${completed} of ${total} steps completed.` : "Preparing the next step…";
    updateSearchProgress(label, message, "working");
    renderFlowProgress(flowStage, "working", label, message, base + ratio * span);
  }
  box.append(
    element("strong", "", data.refresh_only ? `${data.status} · checking component information` : `${data.status} · ${progress.completed_searches}/${progress.total_searches} searches`),
    element("p", "", local
      ? `${providerName}: local lookups ${calls.completed_search_requests || 0}; commercial search calls 0. Product-page fallback may use ScraperAPI credits if configured.`
      : `${providerName} attempts: ${attempts}; successful: ${successful}; failed: ${failed}; cache hits: ${calls.cache_hits || 0}; maximum planned: ${maximumCalls}.`)
  );
  renderLiveActivity(data);
  if (data.candidate_total !== undefined) {
    const counts = Object.entries(data.candidate_counts || {}).map(([part, count]) => `${part} ${count}`).join(" · ");
    box.append(element("p", "", `${data.candidate_total} normalized candidates · ${counts}`));
    box.append(element("p", "", `Product details: ${calls.product_detail_requests || 0} requests · ${calls.product_detail_calls || 0} new calls · ${calls.product_detail_cache_hits || 0} cache hits.`));
    box.append(element("p", "", `CPU-aware compatibility searches: ${calls.dependency_search_requests || 0} requests · ${calls.dependency_search_cache_hits || 0} cache hits · ${calls.dependency_search_failures || 0} failed.`));
    if (data.local_inventory) box.append(element("p", "", `Saved inventory: ${data.local_inventory.lookups || 0} local searches · ${data.local_inventory.offers_added || 0} saved offers added. Prices and stock may be outdated or unknown.`));
    const scraper = data.scraper || {};
    box.append(element("p", "", `Product pages: ${scraper.attempts || 0} attempted · ${scraper.successes || 0} identity-verified · ${scraper.fields_added || 0} specification fields added · ${scraper.price_updates || 0} prices checked · ${scraper.cache_hits || 0} cache hits.`));
  }
  if (data.next_step) box.append(element("small", "", data.next_step));
  if (data.limits_reached?.length) box.append(element("small", "", "The planned request limit was reached. Optimization can continue with the information already collected."));
  if (data.ea_readiness) {
    const readiness = data.ea_readiness;
    box.append(element("strong", readiness.ready ? "" : "review-note", readiness.ready ? "EA preflight passed" : `Needs information before optimization: ${readiness.missing_components.join(", ")}`));
    const list = element("ul", "pool-errors");
    Object.entries(readiness.components || {}).forEach(([component, details]) => {
      const missing = (details.most_common_missing_requirements || []).slice(0, 5).map(row => `${row.field} (${row.count})`).join(", ");
      list.append(element("li", "", `${component}: ${details.eligible}/${details.collected} usable${missing ? ` · missing ${missing}` : ""}`));
    });
    box.append(list);
    if (!readiness.ready && data.recollection_available !== false && Number(data.retry_round || 0) === 0) {
      box.append(element("small", "", commercialFallbackAvailable ? "The system will automatically search missing categories using the configured fallback provider." : "The system will retry missing categories with the selected candidate provider if its request limit permits."));
    } else if (!readiness.ready && data.recollection_available === false) {
      box.append(element("small", "review-note", data.recollection_unavailable_reason || "Further targeted recollection is unavailable. The remaining fields require another specification source or manual review."));
      openSearchDetails();
    }
  }
  if (data.errors?.length) {
    const list = element("ul", "pool-errors");
    data.errors.forEach(error => {
      const component = error.component || "Pipeline";
      const stage = error.stage || (error.band !== undefined ? `band ${error.band}` : "request");
      const message = error.code ? error.code.replaceAll("_", " ").toLowerCase() : error.message || "unknown error";
      list.append(element("li", "", `${component} ${stage}: ${message}`));
    });
    box.append(element("small", "error-text", local
      ? `${data.errors.length} local candidate operations reported errors.`
      : `${data.errors.length} provider operations reported errors. Attempts can consume quota even when they fail.`), list);
  }
  if (data.scraper_errors?.length) {
    const summary = Object.entries(data.scraper_errors.reduce((counts, error) => {
      counts[error.code] = (counts[error.code] || 0) + 1;
      return counts;
    }, {})).map(([code, count]) => `${code.replaceAll("_", " ").toLowerCase()} (${count})`).join(" · ");
    box.append(element("small", "", `Some pages could not provide verified specifications: ${summary}. These fields remain unknown.`));
  }
  if (data.refresh_only && ["COLLECTED", "PARTIAL"].includes(data.status)) appendRefreshReport(box, data);
}
function refreshButton(buildId = null, sourcePoolId = null) {
  const button = element("button", "button secondary", "Update prices and missing details");
  button.type = "button";
  button.setAttribute("data-information-refresh", "true");
  const originPoolId = sourcePoolId || displayedResultPoolId || currentCandidatePoolId;
  button.disabled = Boolean(activeJob || refreshStarting);
  button.addEventListener("click", () => startInformationRefresh(buildId, button, originPoolId));
  return button;
}
function appendPerformanceCoverage(container, coverage) {
  if (!coverage || typeof coverage !== "object") return;
  const components = ["CPU", "GPU"].filter(component => coverage[component] && typeof coverage[component] === "object");
  if (!components.length) return;
  const summary = components.map(component => `${component} ${coverage[component].eligible_for_search ?? 0}/${coverage[component].collected ?? 0} collected`).join(" · ");
  const limited = components.some(component => Number(coverage[component].eligible_for_search || 0) < 5);
  container.append(element("p", "review-note", `Searchable performance candidates: ${summary}. ${limited ? "The searchable pool is limited. Recommendations rank the evaluated candidates and can omit other market models." : "Recommendations compare the evaluated candidates in this pool."}`));
  const details = element("details");
  details.append(element("summary", "", "Candidate coverage and excluded parts"));
  const reasonText = reason => {
    const value = String(reason);
    if (value === "no_valid_offer_or_currency") return "No usable offer with a confirmed currency";
    if (value === "component_over_total_budget") return "Part exceeds the whole-PC budget";
    if (value.startsWith("prediction:")) return `Performance estimate unavailable: ${value.slice(11).replaceAll("_", " ")}`;
    if (value.startsWith("model_input:")) return `Missing model feature: ${value.slice(12).replaceAll("_", " ")}`;
    return value.replaceAll("_", " ");
  };
  for (const component of components) {
    const data = coverage[component];
    details.append(element("p", "", `${component}: ${data.valid_offer ?? 0} with usable offers · ${data.required_predictions_available ?? 0} with the required performance estimates · ${data.eligible_for_search ?? 0} eligible for search.`));
    const examples = data.highest_priced_blocked_examples || data.blocked_examples || [];
    if (Array.isArray(examples) && examples.length) {
      const list = element("ul", "pool-errors");
      examples.slice(0, 5).forEach(row => {
        const price = Number.isFinite(row.observed_price) ? ` · listed ${["CAD", "USD", "JPY"].includes(row.currency) ? money(row.observed_price, row.currency) : `${formatNumber(row.observed_price)} (currency unconfirmed)`}` : "";
        const reasons = Array.isArray(row.reasons) ? row.reasons.map(reasonText).join("; ") : "Missing required product data";
        list.append(element("li", "", `${row.name || component}${price}: ${reasons}.`));
      });
      details.append(list);
    }
  }
  container.append(details);
}
function appendRefinementStatus(container, refinement) {
  if (!refinement || typeof refinement !== "object") return;
  const counts = [];
  if (Number.isFinite(refinement.round)) counts.push(`round ${refinement.round}/${refinement.max_rounds ?? 2}`);
  if (Number.isFinite(refinement.targets_count)) counts.push(`${refinement.targets_count} targeted products`);
  if (Number.isFinite(refinement.provider_calls)) counts.push(`${refinement.provider_calls} supplementation calls used`);
  if (Number.isFinite(refinement.remaining_calls)) counts.push(`${refinement.remaining_calls} calls left in this workflow`);
  if (counts.length) container.append(element("p", "", counts.join(" · ")));
  if (refinement.status) container.append(element("small", "", String(refinement.status).replaceAll("_", " ")));
  if (refinement.reason) container.append(element("p", "review-note", refinement.reason));
}
function renderOptimizationResult(result) {
  const keepPrevious = !result.recommendations?.length && Boolean(displayedResult?.recommendations?.length);
  const box = keepPrevious ? $("pool-status") : $("optimization-results"); box.replaceChildren(); box.hidden = false;
  if (!keepPrevious) {
    displayedResult = result; displayedResultPoolId = result.pool_id || currentCandidatePoolId;
    displayedResultRequest = result.request || workingRequest || {budget: result.budget, currency: result.currency, profile: result.profile};
    showResultContext(Boolean(result.result_is_previous)); syncJobUrl();
  } else showResultContext(true);
  const verifiedBuilds = result.verified_builds_found ?? result.compatible_builds_found ?? 0;
  const conditionalBuilds = result.conditional_builds_found ?? 0;
  const eligibleBuilds = result.eligible_builds_found ?? verifiedBuilds + conditionalBuilds;
  const shown = (result.recommendations || []).length + (result.alternatives || []).length;
  const collection = result.collection || {};
  const onlinePool = collection.dynamic_online_search === true || String(collection.provider_mode || "").startsWith("scraperapi");
  const summary = element("div", "result-summary");
  summary.append(element("h3", "", shown ? `${shown} build options` : "No matching builds yet"),
    element("p", "", shown ? `${onlinePool ? "Online listings from this search. " : "Saved candidate inventory. "}Highest predicted performance first. Index: higher is better; reference = 100.` : "Try adjusting your budget or preferences."));
  box.append(summary);
  const diagnostics = element("details", "secondary-details");
  diagnostics.append(element("summary", "", "How these builds were found"));
  diagnostics.append(
    element("p", "", `${result.evaluated_unique_builds || 0} builds evaluated · ${eligibleBuilds} eligible within budget · ${verifiedBuilds} passed modeled compatibility checks · ${conditionalBuilds} conditional · ${result.pareto_builds_found || 0} Pareto builds.`)
  );
  const verificationStatuses = result.diagnostics?.verification_statuses || {};
  const compatibilityFailures = result.diagnostics?.most_common_failures || [];
  const missingCompatibility = result.diagnostics?.most_common_missing_fields || [];
  if (Object.keys(verificationStatuses).length || compatibilityFailures.length) {
    const knownConflicts = Number(verificationStatuses.INCOMPATIBLE || 0);
    const unknownBuilds = Number(verificationStatuses.UNVERIFIED || 0);
    diagnostics.append(element("p", "review-note", `Compatibility summary: ${knownConflicts} builds had a known conflict and ${unknownBuilds} had specifications that could not be verified. Conditional recommendations are ranked estimates, not confirmed assemblies.`));
    if (compatibilityFailures.length) diagnostics.append(element("p", "", `Known conflicts: ${compatibilityFailures.slice(0, 4).map(row => `${String(row.check).replaceAll("_", " ")} (${row.count})`).join(" · ")}.`));
    if (missingCompatibility.length) diagnostics.append(element("p", "", `Most common missing checks: ${missingCompatibility.slice(0, 5).map(row => `${String(row.field).replaceAll("_", " ")} (${row.count})`).join(" · ")}.`));
  }
  appendPerformanceCoverage(diagnostics, result.performance_candidate_coverage);
  appendRefinementStatus(diagnostics, result.refinement);
  if (latestRefreshReport) appendRefreshReport(diagnostics, latestRefreshReport);
  if (!result.recommendations?.length) {
    updateSearchProgress("No new matching builds", keepPrevious ? "Your previous builds remain available. Review the reason below before trying again." : "Review the reason below or change your preferences.", "attention");
    if (keepPrevious) openSearchDetails();
    const needsReview = ["NO_FEASIBLE_BUILDS", "BLOCKED_MISSING_COMPONENT_CANDIDATES"].includes(result.status);
    setPipelineStage("recommend", needsReview ? "" : "error");
    const missing = result.diagnostics?.most_common_missing_fields || [];
    const failures = result.diagnostics?.most_common_failures || [];
    const failureNames = new Set(failures.map(row => row.check));
    let reason = "No build met the selected compatibility policy, capacity, budget, and performance requirements.";
    if (result.status === "BLOCKED_MISSING_COMPONENT_CANDIDATES") {
      reason = `Missing priced candidates: ${(result.missing_components || []).join(", ")}.`;
    } else if (Number.isFinite(result.diagnostics?.min_evaluated_feasible_price)) {
      reason = "No evaluated build fits this budget. Eligible builds were found above the limit.";
    } else if (failureNames.has("socket.cpu_motherboard")) {
      reason = "No compatible build: the available CPU and motherboard sockets do not match.";
    } else if (failureNames.has("socket.cpu_support")) {
      reason = "No compatible build: motherboard CPU/BIOS support could not be confirmed.";
    } else if (failureNames.has("cooling.socket")) {
      reason = "No compatible build: the available CPU cooler does not support the selected CPU socket.";
    }
    box.append(element("p", needsReview ? "review-note" : "error-text", reason));
    const minPrice = result.diagnostics?.min_evaluated_feasible_price;
    if (Number.isFinite(minPrice)) box.append(element("p", "", `The cheapest eligible build evaluated was ${money(minPrice, result.currency)}; this is not a global minimum.`));
    if (missing.length) box.append(element("p", "", `Most common missing specifications: ${missing.slice(0, 6).map(x => `${x.field} (${x.count})`).join(" · ")}`));
    if (failures.length) box.append(element("p", "", `Most common incompatibilities: ${failures.slice(0, 6).map(x => `${x.check} (${x.count})`).join(" · ")}`));
    const socketExample = (result.diagnostics?.failure_examples || []).find(row => row.check === "socket.cpu_motherboard");
    if (socketExample?.evidence) {
      const cpuSocket = socketExample.evidence["CPU.socket"] || "unknown";
      const boardSocket = socketExample.evidence["Motherboard.socket"] || "unknown";
      box.append(element("p", "", `Example: CPU socket ${cpuSocket}; motherboard socket ${boardSocket}.`));
    }
    box.append(diagnostics);
    return;
  }
  updateSearchProgress("Recommendations ready", "Review the ranked builds below. Prices and compatibility notes remain visible on each card.", "done");
  // The progress component already carries the final status; avoid repeating
  // the same success message above the result cards.
  $("search-progress").hidden = true;
  $("pool-plan").hidden = true; $("pool-start").hidden = true;
  setPipelineStage("recommend", "done");
  const highlightLabels = {};
  for (const [key, label] of [["highest_performance", "Recommended"], ["best_value", "Best value"], ["lowest_price", "Lowest price"], ["lowest_uncertainty", "Lower uncertainty"]]) {
    const id = result.highlights?.[key];
    if (id && !highlightLabels[id]) highlightLabels[id] = label;
  }
  function buildConfidence(build) {
    const verification = build.verification || {};
    const clauses = Object.values(verification.checks || {}).flatMap(check => check.clauses || []);
    const passed = clauses.filter(clause => clause.status === "PASS").length;
    const failed = clauses.some(clause => clause.status === "FAIL");
    const total = clauses.length;
    const share = total ? passed / total : 0;
    const level = failed ? "low" : verification.status === "COMPATIBLE" || share >= 0.8 ? "high" : share >= 0.4 ? "medium" : "low";
    return {passed, total, level, share};
  }
  const medianOf = values => { const v = [...values].sort((a, b) => a - b); const m = Math.floor(v.length / 2); return v.length ? (v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2) : null; };
  const priceSamples = {};
  [...(result.recommendations || []), ...(result.alternatives || [])].forEach(build => {
    const seen = new Set();
    Object.entries(build.parts || {}).forEach(([component, part]) => {
      if (!Number.isFinite(part.price) || part.price <= 0 || seen.has(part.id)) return;
      seen.add(part.id);
      (priceSamples[component] ||= new Map()).set(part.id, part.price);
    });
  });
  const priceMedians = {};
  Object.entries(priceSamples).forEach(([component, map]) => { if (map.size >= 4) priceMedians[component] = medianOf([...map.values()]); });
  function priceOutliers(build) {
    return Object.entries(build.parts || {}).flatMap(([component, part]) => {
      const median = priceMedians[component];
      if (!median || !Number.isFinite(part.price)) return [];
      const ratio = part.price / median;
      if (ratio < 0.6) return [`${component} ${money(part.price, part.currency)} is ${Math.round((1 - ratio) * 100)}% below the median ${money(median, part.currency)} of the listings found, so the listing may be wrong`];
      if (ratio > 1.6) return [`${component} ${money(part.price, part.currency)} is ${Math.round((ratio - 1) * 100)}% above the median ${money(median, part.currency)} of the listings found`];
      return [];
    });
  }
  function likelyFit(build) {
    const name = component => String(build.parts?.[component]?.name || "").toLowerCase();
    const socketOfCpu = text => {
      let m = text.match(/\b(?:core\s*)?i[3579][ -]?(1[0-4])\d{3}/) || text.match(/core ultra\s*[3579]?\s*(2)\d{2}/);
      if (m) { const g = Number(m[1]); return g === 2 ? "LGA1851" : g >= 12 ? "LGA1700" : g >= 10 ? "LGA1200" : null; }
      m = text.match(/ryzen\s*[3579]\s*(\d)\d{3}/);
      if (m) return Number(m[1]) >= 7 ? "AM5" : Number(m[1]) >= 3 ? "AM4" : null;
      return null;
    };
    const socketOfBoard = text => {
      if (/\b[zhb](610|660|760|690|670|770|790)\b/.test(text)) return "LGA1700";
      if (/\b(x870|x670|b650|b850|a620|b840)/.test(text)) return "AM5";
      if (/\b(x570|b550|a520|b450|x470|a320|b350|x370)\b/.test(text)) return "AM4";
      if (/\b[zhb](490|470|590|560|510|410)\b/.test(text)) return "LGA1200";
      return null;
    };
    const ddrOf = text => (text.match(/ddr\s?([45])/) || [])[1] || null;
    const notes = [];
    const cpu = socketOfCpu(name("CPU")), board = socketOfBoard(name("Motherboard"));
    if (cpu && board) notes.push(cpu === board ? {ok: true, text: `CPU and motherboard both look like ${cpu}`} : {ok: false, text: `CPU looks like ${cpu} but the motherboard looks like ${board}`});
    const ramGen = ddrOf(name("RAM")), boardGen = ddrOf(name("Motherboard"));
    if (ramGen && boardGen) notes.push(ramGen === boardGen ? {ok: true, text: `RAM and motherboard are both DDR${ramGen}`} : {ok: false, text: `RAM is DDR${ramGen} but the motherboard is DDR${boardGen}`});
    return notes;
  }
  function renderBuild(build, label) {
    const card = element("article", "recommendation-card");
    const verification = build.verification || {};
    const conditional = build.conditional === true || verification.status === "UNVERIFIED";
    const publicParts = Object.values(build.parts || {});
    const confidence = buildConfidence(build);
    const verifiedPrices = publicParts.filter(part => part.current_price_verified === true).length;
    card.append(element("h4", "recommendation-label", label));
    const numbers = element("div", "build-summary");
    const price = element("div");
    price.append(element("strong", "build-price", money(build.total_price, build.currency)), element("small", "", "Estimated total"));
    const performance = element("div", "build-performance");
    performance.append(element("strong", "score-number", formatNumber(build.performance_score)), element("span", "", "Performance index"));
    numbers.append(price, performance); card.append(numbers);
    const priceNote = verifiedPrices === 0
      ? (onlinePool
        ? "Live listing prices, fetched just now · not confirmed on the sellers' pages."
        : "0 direct checkout prices verified · these are search-listing estimates and may be stale.")
      : verifiedPrices < publicParts.length
        ? (onlinePool
          ? `${verifiedPrices} of ${publicParts.length} prices confirmed on the seller's page · the rest are live listing prices, fetched just now, not confirmed on the seller's page.`
          : `${verifiedPrices} of ${publicParts.length} direct prices checked · the remaining prices are search estimates.`)
        : "All listed prices were checked recently · verify stock before purchase.";
    card.append(element("p", "estimate-note", priceNote));
    const outliers = priceOutliers(build);
    if (outliers.length) card.append(element("p", "review-note price-outlier", `Price check: ${outliers.join("; ")}.`));
    const fit = likelyFit(build);
    if (fit.length) card.append(element("p", fit.every(item => item.ok) ? "estimate-note" : "review-note", `${fit.every(item => item.ok) ? "Name-only hint — not a compatibility result" : "Name-only conflict hint — verify with specifications"}: ${fit.map(item => item.text).join("; ")}.`));

    const compact = element("table", "card-specs");
    compact.setAttribute("aria-label", `${label} key parts`);
    const partLabel = (component, part) => {
      const features = part.features || {};
      if (component === "RAM" && Number.isFinite(features.capacity_gb)) return `${formatNumber(features.capacity_gb, 0)} GB ${features.memory_type || features.generation || "RAM"}`;
      if (component === "SSD" && Number.isFinite(features.capacity_gb)) return `${formatNumber(features.capacity_gb, 0)} GB ${features.interface || "SSD"}`;
      return String(features.model || part.name || "Not available")
        .replace(/\bamd\b/gi, "AMD").replace(/\bryzen\b/gi, "Ryzen")
        .replace(/\bintel\b/gi, "Intel").replace(/\bcore\b/gi, "Core")
        .replace(/\bgeforce\b/gi, "GeForce").replace(/\brtx\b/gi, "RTX")
        .replace(/\bgtx\b/gi, "GTX").replace(/\bradeon\b/gi, "Radeon");
    };
    for (const component of ["CPU", "GPU", "RAM", "SSD"]) {
      const part = build.parts?.[component];
      if (!part) continue;
      const row = element("tr"); const heading = element("th", "", component); heading.scope = "row";
      row.append(heading, element("td", "", partLabel(component, part))); compact.append(row);
    }
    card.append(compact, element("span", `compatibility-badge ${conditional ? "conditional" : verification.status === "COMPATIBLE" ? "checked" : "unknown"}`, conditional ? `Unverified · ${confidence.passed} of ${confidence.total} checks confirmed` : verification.status === "COMPATIBLE" ? "Modeled compatibility checks passed" : "Compatibility not confirmed"));

    const details = element("details", "card-details");
    details.append(element("summary", "", "View full build and checks"));
    const parts = element("table", "parts-table");
    parts.setAttribute("aria-label", `${label} complete parts list`);
    const priceDetails = element("ul", "pool-errors");
    Object.entries(build.parts || {}).forEach(([component, part]) => {
      const row = element("tr"); const heading = element("th", "", component); heading.scope = "row";
      const product = element("td", "", part.name);
      const source = safeLink(part.url);
      if (source) {
        const searchListing = /(^|\.)google\.(com|ca|co\.jp)$/.test(new URL(source).hostname.toLowerCase());
        const link = element("a", "product-link", searchListing ? "Search listing ↗" : "View seller ↗");
        link.href = source; link.target = "_blank"; link.rel = "noopener noreferrer";
        product.append(element("br"), link);
      }
      row.append(heading, product, element("td", "", money(part.price, build.currency))); parts.append(row);
      const observed = part.price_observed_at ? `${part.price_status || "unknown"} · ${new Date(part.price_observed_at).toLocaleDateString()}` : "date unknown";
      priceDetails.append(element("li", "", `${component}: ${part.current_price_verified ? "current price checked" : (onlinePool ? "live listing price, not confirmed on the seller's page" : "price unconfirmed")} · ${observed} · stock ${part.availability || "unknown"}.`));
    });
    details.append(parts);
    const review = element("details", "secondary-details");
    review.append(element("summary", "", "Price and compatibility notes"), priceDetails);
    const missingFields = Array.isArray(verification.missing_fields) ? verification.missing_fields : [];
    const unknownChecks = Object.values(verification.checks || {}).flatMap(check => Array.isArray(check?.clauses) ? check.clauses : []).filter(clause => clause.status === "UNKNOWN");
    const messages = [...new Set([...unknownChecks.map(check => check.message || check.id), ...(verification.warnings || [])].filter(Boolean))];
    if (messages.length) {
      const list = element("ul", "pool-errors");
      messages.forEach(message => list.append(element("li", "", message)));
      review.append(element("p", "", "Check these details before buying:"), list);
    }
    if (missingFields.length) review.append(element("p", "", `Unconfirmed fields: ${missingFields.map(field => String(field).replaceAll("_", " ")).join(", ")}.`));
    details.append(review);

    const breakdown = element("details", "secondary-details");
    breakdown.append(element("summary", "", "Performance estimate details"), element("p", "", "This index compares model predictions for your selected usage; the reference is 100. It is not measured whole-PC speed."),
      element("p", "", build.performance_interval_90 ? `Experimental 90% range: ${formatNumber(build.performance_interval_90.lower)}–${formatNumber(build.performance_interval_90.upper)}. This is not a guarantee for a new build.` : "Prediction range unavailable."));
    const metricNames = {CPU: "CPU compute", CPU_render: "CPU rendering", GPU_compute: "GPU compute", GPU_render: "GPU rendering", RAM: "RAM", SSD: "SSD", HDD: "HDD"};
    const componentRows = Object.entries(build.component_scores || {}).filter(([key, value]) => metricNames[key] && Number.isFinite(value));
    const scores = element("ul", "pool-errors");
    componentRows.forEach(([key, value]) => scores.append(element("li", "", `${metricNames[key]}: ${formatNumber(value)} (reference 100)`)));
    breakdown.append(scores);
    if (Number.isFinite(build.equal_weight_sensitivity_score)) breakdown.append(element("p", "", `Equal-weight comparison index: ${formatNumber(build.equal_weight_sensitivity_score)}.`));
    details.append(breakdown);
    card.append(details);
    return card;
  }
  const entries = [
    ...result.recommendations.map((build, index) => ({build, label: highlightLabels[build.build_id] || (index === 0 ? "Recommended" : `Option ${index + 1}`)})),
    ...(result.alternatives || []).map((build, index) => ({build, label: highlightLabels[build.build_id] || `Alternative ${index + 1}`}))
  ].map(entry => ({...entry, confidence: buildConfidence(entry.build)}));
  // Show the builds whose compatibility is best confirmed first; keep weakly confirmed ones out of the main view.
  let reliable = entries.filter(entry => entry.confidence.level !== "low");
  const noneConfirmed = reliable.length === 0;
  if (noneConfirmed) reliable = [...entries].sort((a, b) => b.confidence.share - a.confidence.share).slice(0, 3);
  const lowConfidence = entries.filter(entry => !reliable.includes(entry));
  const grid = element("div", "recommendation-grid");
  reliable.forEach(entry => grid.append(renderBuild(entry.build, entry.label)));
  const reliabilityNote = noneConfirmed
    ? "No build could be fully confirmed with the product data available. These are the three with the most compatibility checks confirmed; each still needs checking before purchase."
    : "Builds are shown here when most of their compatibility checks were confirmed from product data.";
  box.append(element("p", "review-note", reliabilityNote));
  box.append(grid);
  if (lowConfidence.length) {
    const lower = element("details", "secondary-details lower-confidence");
    lower.append(element("summary", "", `Lower-confidence builds (${lowConfidence.length}) · most compatibility checks unconfirmed`));
    const lowerGrid = element("div", "recommendation-grid");
    lowConfidence.forEach(entry => lowerGrid.append(renderBuild(entry.build, entry.label)));
    lower.append(lowerGrid); box.append(lower);
  }
  box.append(element("p", "comparison-note", "Performance index: higher is better for your selected usage; reference = 100. Prices and compatibility still need checking before purchase."), diagnostics);

}
function stoppedJob(status, stage, poolId) {
  finishActiveJob();
  const box = $("pool-status"); box.replaceChildren(); box.hidden = false;
  const cancelled = status.status === "CANCELLED";
  updateSearchProgress(cancelled ? "Search cancelled" : "Search needs attention", displayedResult ? "Your previous builds are still available. Review the next steps below." : "Review the next steps below to continue.", "attention");
  openSearchDetails();
  box.append(element("strong", "", cancelled ? "Search cancelled" : "Search needs attention"), element("p", "", status.message || `${stage === "optimization" ? "Optimization" : "Collection"} ${String(status.status || "stopped").toLowerCase()}.`));
  if (displayedResult) {box.append(element("p", "", "The previous recommendation remains visible with its original criteria.")); showResultContext(true);}
  if (status.retryable || !cancelled) {
    const resume = element("button", "button secondary", "Check this job again — no new search"); resume.type = "button";
    resume.addEventListener("click", () => {beginActiveJob(poolId, stage, status.request || workingRequest); if (stage === "optimization") pollOptimization(poolId); else pollCandidatePool(poolId);});
    box.append(resume);
  }
  if (stage === "optimization" && status.retryable) {
    const retry = element("button", "button secondary", "Retry optimization"); retry.type = "button";
    retry.addEventListener("click", () => {currentCandidatePoolId = poolId; startOptimization();}); box.append(retry);
  }
  setPipelineStage(stage === "optimization" ? "optimize" : "collect", cancelled ? "" : "error");
}
async function pollOptimization(poolId, revision = recommendationRevision, failureCount = 0) {
  if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
  clearTimeout(optimizationPollTimer);
  try {
    const status = await api("pool_optimization_status", {pool_id: poolId});
    if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
    if (status.request) workingRequest = status.request;
    if (status.refinement_activity) renderLiveActivity(status.refinement_activity);
    const box = $("pool-status"); box.replaceChildren(); box.hidden = false;
    box.append(element("strong", "", status.status === "REFINING" ? "Checking targeted product details" : status.status), element("p", "", status.status === "REFINING" ? "The system is checking missing or suspect specifications before evaluating the builds again. Previous recommendations remain visible." : status.status === "OPTIMIZING" ? "Generating and checking PC builds…" : `${status.evaluated_unique_builds || 0} unique builds evaluated.`));
    appendRefinementStatus(box, status.refinement);
    if (["QUEUED", "OPTIMIZING", "REFINING"].includes(status.status)) {
      updateSearchProgress(status.status === "REFINING" ? "Checking missing details…" : "Comparing builds…", status.status === "REFINING" ? "We are updating promising parts, then comparing the builds again." : "Finding the strongest options within your budget.");
      setPipelineStage("optimize");
      optimizationPollTimer = setTimeout(() => pollOptimization(poolId, revision), 1500);
    } else if (["CANCELLED", "INTERRUPTED", "ERROR", "FAILED"].includes(status.status)) {
      let restoreFailed = false;
      if (status.result_available && !displayedResult?.recommendations?.length && !displayedResult?.alternatives?.length) {
        try {
          const retained = await api("pool_optimization_result", {pool_id: poolId});
          if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
          if (retained.recommendations?.length || retained.alternatives?.length) {
            renderOptimizationResult({...retained, result_is_previous: true, request: retained.request || {
              budget: retained.budget, currency: retained.currency, profile: retained.profile,
              compatibility_policy: retained.compatibility_policy
            }});
          }
        } catch {restoreFailed = true;}
      }
      if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
      stoppedJob(status, "optimization", poolId);
      if (restoreFailed) $("pool-status").append(element("p", "review-note", "Saved candidates could not be loaded. Check this job again to retry without a new product search."));
    } else if (status.result_available) {
      const result = await api("pool_optimization_result", {pool_id: poolId});
      if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
      currentCandidatePoolId = result.pool_id || poolId;
      if (result.request) workingRequest = result.request;
      finishActiveJob();
      renderOptimizationResult(result); $("pool-optimize").hidden = false; $("pool-optimize").textContent = "Run optimization again";
      if (latestRefreshReport) notify("Refresh completed. New verified information was applied where available; unresolved fields remain marked for review.");
      else notify("");
    } else {
      stoppedJob({...status, message: status.message || "The optimizer did not produce a result."}, "optimization", poolId);
    }
  } catch (error) {showPollingRecovery(poolId, "optimization", revision, error, failureCount);}
}
async function startOptimization() {
  if (!currentCandidatePoolId || activeOptimizationPool === currentCandidatePoolId || startingRequest) return;
  const revision = recommendationRevision, poolId = currentCandidatePoolId;
  activeOptimizationPool = poolId;
  beginActiveJob(poolId, "optimization", workingRequest);
  $("pool-optimize").disabled = true; $("pool-optimize").textContent = "Optimizing builds…";
  setPipelineStage("optimize");
  const operation = startRequest("pool_optimize", {pool_id: poolId}, {compatibility_policy: workingRequest?.compatibility_policy || $("pool-compatibility-policy").value || "exploratory"}, workingRequest);
  startingRequest = operation;
  try {
    await operation;
    if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) {rememberCancellation({poolId, stage: "optimization"}); return;}
    pollOptimization(poolId, revision);
  } catch (error) {
    if (revision !== recommendationRevision) return;
    if (error.httpStatus === 409) {pollOptimization(poolId, revision); return;}
    finishActiveJob(); updateSearchProgress("Search needs attention", "See the message below. Your previous builds remain available.", "attention"); notify(error.message, true); showResultContext(Boolean(displayedResult));
    $("pool-optimize").textContent = "Try optimization again";
    if (pendingStart) showPendingStartRecovery();
  } finally {if (startingRequest === operation) startingRequest = null;}
}
async function startRecollection(poolId, automatic = false) {
  if (!poolId || recollectionStarting || startingRequest) return;
  const revision = recommendationRevision;
  recollectionStarting = true; collectionInProgress = true;
  $("pool-recollect").disabled = true; $("pool-recollect").textContent = "Collecting missing parts…";
  $("pool-optimize").hidden = true; setPipelineStage("collect");
  const operation = startRequest("pool_recollect", {pool_id: poolId}, {}, workingRequest);
  startingRequest = operation;
  try {
    const job = await operation;
    if (revision !== recommendationRevision) {rememberCancellation({poolId: job.pool_id, stage: "collection"}); return;}
    beginActiveJob(job.pool_id, "collection", job.request || workingRequest); renderPoolStatus(job);
    if (automatic) notify(`Collecting missing categories: ${(job.recollection?.target_components || []).join(", ")}.`);
    pollCandidatePool(job.pool_id, revision);
  } catch (error) {
    if (revision !== recommendationRevision) return;
    finishActiveJob(); updateSearchProgress("Collection needs attention", "See the message below before trying again.", "attention"); notify(error.message, true); setPipelineStage("verify", "error"); $("pool-recollect").hidden = false;
    if (pendingStart) showPendingStartRecovery();
  } finally {
    if (startingRequest === operation) startingRequest = null;
    if (revision === recommendationRevision) {recollectionStarting = false; $("pool-recollect").disabled = false; $("pool-recollect").textContent = "Collect missing parts again";}
  }
}
async function startInformationRefresh(buildId = null, button = null, sourcePoolId = null) {
  const poolId = sourcePoolId || displayedResultPoolId || currentCandidatePoolId;
  if (!poolId || activeJob || refreshStarting || startingRequest) return;
  const revision = recommendationRevision;
  refreshStarting = true; collectionInProgress = true; currentRefreshButton = button;
  const request = poolId === displayedResultPoolId ? displayedResultRequest : workingRequest;
  lockRefreshButtons(true);
  if (button) button.textContent = "Checking product pages…";
  notify("Updating product information. Previous recommendations remain visible; paid API calls may be used.");
  let operation;
  try {
    await cancelPreviousJob();
    if (revision !== recommendationRevision) return;
    operation = startRequest("pool_refresh", {pool_id: poolId}, buildId ? {build_id: buildId} : {}, request);
    startingRequest = operation;
    const job = await operation;
    if (revision !== recommendationRevision) {rememberCancellation({poolId: job.pool_id, stage: "collection"}); return;}
    optimizeAfterRefresh = true; latestRefreshReport = null;
    if (request) restoreRequestControls(request);
    beginActiveJob(job.pool_id, "collection", job.request || request);
    $("pool-optimize").hidden = true; setPipelineStage("collect"); renderPoolStatus(job);
    pollCandidatePool(job.pool_id, revision);
  } catch (error) {
    if (revision !== recommendationRevision) return;
    finishActiveJob(); updateSearchProgress("Update could not finish", "Your previous builds remain available. See the message below.", "attention"); notify(error.message, true); showResultContext(Boolean(displayedResult));
    if (pendingStart) showPendingStartRecovery();
  } finally {if (operation && startingRequest === operation) startingRequest = null;}
}
async function pollCandidatePool(poolId, revision = recommendationRevision, failureCount = 0) {
  if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
  clearTimeout(poolPollTimer);
  try {
    const status = await api("pool_status", {pool_id: poolId});
    if (revision !== recommendationRevision || currentCandidatePoolId !== poolId) return;
    if (status.request) workingRequest = status.request;
    renderPoolStatus(status);
    if (["QUEUED", "COLLECTING"].includes(status.status)) poolPollTimer = setTimeout(() => pollCandidatePool(poolId, revision), 1500);
    else if (["COLLECTED", "PARTIAL"].includes(status.status)) {
      collectionInProgress = false;
      $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
      $("pool-start").textContent = status.status === "PARTIAL" ? "Retry collection" : "Collect again";
      const readiness = status.ea_readiness;
      if (status.refresh_only) latestRefreshReport = status;
      if (readiness?.ready) {
        $("pool-optimize").hidden = false; $("pool-recollect").hidden = true; setPipelineStage("verify", "done");
        const continueOptimization = !status.refresh_only || optimizeAfterRefresh;
        optimizeAfterRefresh = false;
        if (continueOptimization) await startOptimization(); else finishActiveJob();
      } else {
        finishActiveJob(); $("pool-optimize").hidden = true;
        $("pool-recollect").hidden = status.refresh_only || status.recollection_available === false;
        setPipelineStage("verify", "");
        if (readiness && !status.refresh_only && status.recollection_available !== false && Number(status.retry_round || 0) === 0) await startRecollection(poolId, true);
        if (status.refresh_only) {optimizeAfterRefresh = false; notify("No usable update was found. Previous recommendations remain visible; review the refresh details before retrying."); showResultContext(true);}
      }
    } else if (["CANCELLED", "INTERRUPTED", "ERROR", "FAILED"].includes(status.status)) stoppedJob(status, "collection", poolId);
    else throw new Error(status.message || `Candidate collection stopped with status ${status.status}.`);
  } catch (error) {showPollingRecovery(poolId, "collection", revision, error, failureCount);}
}
async function planCandidatePool() {
  const revision = recommendationRevision, request = candidatePoolPayload();
  notify("");
  updateSearchProgress("Preparing your search…", "Checking search scope and request limits. No product search has started.");
  $("pool-plan-button").disabled = true; $("pool-start").hidden = true;
  try {
    const plan = await api("pool_plan", {}, request);
    if (revision !== recommendationRevision) return;
    candidatePoolRequest = request;
    renderPoolPlan(plan);
    // A single user action drives the complete flow. The bounded plan is
    // rendered first, then the same request continues into collection.
    await startCandidatePool();
  }
  catch (error) {if (revision !== recommendationRevision) return; updateSearchProgress("Search could not be prepared", "Check the message below and try again.", "attention"); notify(error.message, true); setPipelineStage("plan", "error"); candidatePoolPlan = null; candidatePoolRequest = null;}
  finally {
    if (revision === recommendationRevision && !collectionInProgress && !activeOptimizationPool && !activeJob) $("pool-plan-button").disabled = false;
  }
}
async function startCandidatePool() {
  if (startingRequest) {notify("Waiting for the previous start request to be confirmed. Existing results remain visible."); return;}
  if (!candidatePoolPlan || !candidatePoolRequest || collectionInProgress || activeOptimizationPool || refreshStarting) return;
  const revision = recommendationRevision, request = candidatePoolRequest;
  collectionInProgress = true; latestRefreshReport = null; optimizeAfterRefresh = false;
  $("pool-plan").hidden = true;
  $("pool-start").textContent = "Collecting candidates…"; $("pool-start").disabled = true; $("pool-plan-button").disabled = true;
  setPipelineStage("collect"); showResultContext(Boolean(displayedResult));
  let operation;
  try {
    await cancelPreviousJob();
    if (revision !== recommendationRevision) return;
    operation = startRequest("pool_create", {}, request, request); startingRequest = operation;
    const job = await operation;
    if (revision !== recommendationRevision) {rememberCancellation({poolId: job.pool_id, stage: "collection"}); return;}
    beginActiveJob(job.pool_id, "collection", job.request || candidatePoolPlan.request || request);
    $("pool-optimize").hidden = true; $("pool-recollect").hidden = true;
    renderPoolStatus(job); pollCandidatePool(job.pool_id, revision);
  } catch (error) {
    if (revision !== recommendationRevision) return;
    finishActiveJob(); updateSearchProgress("Search could not start", "See the message below before trying again.", "attention"); notify(error.message, true); showResultContext(Boolean(displayedResult)); setPipelineStage("collect", "error");
    if (pendingStart) showPendingStartRecovery();
  } finally {if (operation && startingRequest === operation) startingRequest = null;}
}
function markChanged(resetChecks = true) {
  buildRevision += 1;
  if (resetChecks) {state.example_only = false; $("example-label").hidden = true;}
  if (resetChecks) state.compatibility = Object.fromEntries(Object.keys(CHECKS).map(k => [k, null]));
  $("total-score").textContent = "—";
  $("total-status").textContent = "Build updated. Evaluate again to refresh the results.";
  $("metric-rows").replaceChildren();
  $("component-results").replaceChildren();
  $("prediction-notes").hidden = true;
  $("prediction-section").hidden = true;
  renderScoreCards();
}
function renderParts() {
  $("build-parts").replaceChildren();
  for (const part of PARTS) {
    const selected = state.selections[part];
    const hasFeatures = Object.values(state.features[part] || {}).some(v => v !== null && v !== "");
    const button = element("button", `build-part${state.active === part ? " active" : ""}`);
    button.type = "button";
    button.setAttribute("aria-label", `Edit ${part} specifications`);
    button.append(element("span", "part-icon", part));
    const copy = element("span", "part-copy");
    copy.append(element("strong", "", PART_NAMES[part]), element("span", "", selected?.title || (hasFeatures ? "Manual specifications" : "Add a component")));
    button.append(copy, element("span", "part-tail", hasFeatures ? "✓" : "+"));
    button.addEventListener("click", () => {
      state.active = part;
      $("advanced-details").open = true;
      renderEditor();
      renderParts();
    });
    $("build-parts").append(button);
  }
  const totals = {};
  for (const selection of Object.values(state.selections)) {
    if (typeof selection.price === "number") totals[selection.currency] = (totals[selection.currency] || 0) + selection.price;
  }
  $("build-price").textContent = Object.entries(totals).map(([currency, amount]) => money(amount, currency)).join(" + ") || "—";
  const known = Object.values(state.selections).filter(s => typeof s.price === "number").length;
  $("price-note").textContent = known ? `${known} listing price${known === 1 ? "" : "s"} known. Different currencies are kept separate.` : "Choose listings to see their advertised prices.";
}
function renderEditor() {
  if (!state.metadata) return;
  $("component-tabs").replaceChildren();
  for (const part of PARTS) {
    const button = element("button", `tab${part === state.active ? " active" : ""}`, part);
    button.type = "button"; button.setAttribute("role", "tab"); button.setAttribute("aria-selected", String(part === state.active));
    button.addEventListener("click", () => {state.active = part; renderEditor(); renderParts();});
    $("component-tabs").append(button);
  }
  const part = state.active;
  $("editor-title").textContent = `${part} specifications`;
  $("editor-source").textContent = state.selections[part]?.title ? `Review these inputs for ${state.selections[part].title}.` : "Choose a reference model or enter physical specifications. Unknown fields may stay blank.";
  $("feature-fields").replaceChildren();
  for (const field of state.metadata.fields[part]) {
    const container = element("div", "feature-field");
    const label = element("label", "", field.label); label.htmlFor = `feature-${part}-${field.name}`;
    if (!["text", "count", "generation"].includes(field.unit)) label.append(element("span", "", field.unit));
    let input;
    if (field.type === "select") {
      input = element("select"); input.append(new Option("Not specified", ""));
      field.options.forEach(value => input.append(new Option(value, value)));
    } else {
      input = element("input"); input.type = field.type === "number" ? "number" : "text";
      if (field.type === "number") {input.min = "0"; input.step = "any";} else input.maxLength = 160;
      input.placeholder = "Not specified";
    }
    input.id = `feature-${part}-${field.name}`;
    input.value = state.features[part]?.[field.name] ?? "";
    input.addEventListener("change", () => {
      state.features[part] ||= {};
      if (input.value === "") delete state.features[part][field.name];
      else state.features[part][field.name] = field.type === "number" ? Number(input.value) : input.value;
      state.selections[part] = {title: "Manual specifications"};
      syncCapacity(part); markChanged(); renderRequirements(); renderParts();
    });
    container.append(label, input); $("feature-fields").append(container);
  }
  renderConditions();
}
function renderConditions() {
  $("condition-fields").replaceChildren();
  for (const metric of ["gpu_compute", "cpu_render", "gpu_render"]) {
    const label = element("label", "condition-field", METRICS[metric]);
    const select = element("select"); select.id = `condition-${metric}`;
    select.append(new Option("Select benchmark conditions", ""));
    const options = state.metadata.conditions[metric];
    options.forEach((option, index) => {
      const node = new Option(option.label, String(index));
      if (state.conditions[metric]?.context === option.context && state.conditions[metric]?.os === option.os) node.selected = true;
      select.append(node);
    });
    select.addEventListener("change", () => {
      if (select.value === "") delete state.conditions[metric];
      else {const {label: ignored, ...condition} = options[Number(select.value)]; state.conditions[metric] = condition;}
      markChanged(false);
    });
    label.append(select); $("condition-fields").append(label);
  }
}
function syncCapacity(part) {
  const f = state.features[part] || {};
  if (part === "RAM") state.available.ram_gb = f.capacity_gb ?? null;
  if (part === "GPU") state.available.vram_gb = f.vram_gb ?? null;
  if (part === "SSD" || part === "HDD") {
    const drives = [state.features.SSD?.capacity_reported, state.features.HDD?.capacity_reported].filter(v => typeof v === "number");
    state.available.storage_gb = drives.length ? drives.reduce((a, b) => a + b, 0) : null;
  }
}
function renderRequirements() {
  $("capacity-fields").replaceChildren();
  for (const [key, name] of Object.entries(CAPACITIES)) {
    const row = element("div", "capacity-row"); row.append(element("span", "", name));
    for (const section of ["available", "required"]) {
      const input = element("input"); input.type = "number"; input.min = "0"; input.step = "any";
      input.id = `${section}-${key}`; input.value = state[section][key] ?? "";
      input.setAttribute("aria-label", `${name} ${section} capacity in GB`);
      input.addEventListener("change", () => {state[section][key] = input.value === "" ? null : Number(input.value); markChanged(false);});
      row.append(input);
    }
    $("capacity-fields").append(row);
  }
  $("compatibility-fields").replaceChildren();
  for (const [key, name] of Object.entries(CHECKS)) {
    const label = element("label", "", name); const select = element("select");
    select.id = `check-${key}`;
    select.append(new Option("Not checked", ""), new Option("Verified · pass", "true"), new Option("Does not fit · fail", "false"));
    select.value = state.compatibility[key] === null || state.compatibility[key] === undefined ? "" : String(state.compatibility[key]);
    select.addEventListener("change", () => {state.compatibility[key] = select.value === "" ? null : select.value === "true"; markChanged(false);});
    label.append(select); $("compatibility-fields").append(label);
  }
}
function applyPart(part, features, selection) {
  state.features[part] = {...features}; state.selections[part] = selection; state.active = part;
  $("advanced-details").open = true;
  syncCapacity(part); markChanged(); renderEditor(); renderParts(); renderRequirements();
  notify(Object.keys(features).length ? `${part} added. Review the reference specifications and verify compatibility before evaluating.` : `${part} listing added. Enter its specifications or select a matching local reference model.`);
}
function renderListings(data, local = false) {
  $("search-results").replaceChildren();
  if (!data.results.length) {
    const box = element("div", "search-empty"); box.append(element("h3", "", "No matching results"), element("p", "", "Try a model number, another market, or enter specifications manually.")); $("search-results").append(box); return;
  }
  for (const item of data.results) {
    const card = element("article", "product-card");
    if (!local && safeLink(item.thumbnail)) {
      const imageBox = element("div", "product-image"); const img = element("img"); img.src = safeLink(item.thumbnail); img.alt = ""; img.loading = "lazy"; img.referrerPolicy = "no-referrer";
      img.addEventListener("error", () => imageBox.remove()); imageBox.append(img); card.append(imageBox);
    }
    card.append(element("p", "merchant", local ? "LOCAL REFERENCE · REVIEW SPECS" : item.merchant), element("h3", "", local ? item.label : item.title));
    if (!local) card.append(element("div", "product-price", ["market_inferred_unverified", "market_inferred"].includes(item.currency_source) ? `${item.price_text} · currency unverified` : item.price !== null ? money(item.price, item.currency) : item.price_text));
    const match = local ? {candidate: item, status: "REVIEW_REFERENCE"} : item.specification_match;
    const message = match?.candidate ? `Reference: ${match.candidate.name}` : match?.status === "SYSTEM_OR_BUNDLE" ? "System or bundle · review the listing" : "Specifications needed";
    card.append(element("div", "match-status", message));
    if (!local && safeLink(item.url)) {
      const link = element("a", "product-link", item.source_url_type === "search_reference" ? "View search ↗" : "View listing ↗"); link.href = safeLink(item.url); link.target = "_blank"; link.rel = "noopener noreferrer"; card.append(link);
    }
    const button = element("button", "button secondary", local ? "Use reference specs +" : match?.candidate ? "Add & review specs +" : "Add & enter specs +"); button.type = "button";
    if (match?.status === "SYSTEM_OR_BUNDLE") {button.disabled = true; button.textContent = "System / bundle listing";}
    button.addEventListener("click", () => applyPart(data.component, match?.candidate?.features || {}, local ? {title: item.label} : {title: item.title, price: item.price, currency: item.currency, url: item.url, merchant: item.merchant}));
    card.append(button); $("search-results").append(card);
  }
}
async function search(local = false) {
  const query = $("search-query").value.trim();
  if (query.length < 2) {notify("Enter at least two characters to search.", true); return;}
  const component = $("search-component").value;
  $("search-button").disabled = true; $("local-search").disabled = true;
  $("search-summary").textContent = local ? "Finding local reference specifications…" : "Searching the configured candidate inventory…";
  notify("");
  try {
    const data = await api(local ? "catalog" : "search", {component, q: query, country: $("search-country").value, limit: local ? 12 : 8});
    renderListings(data, local);
    $("search-summary").textContent = local ? `${data.results.length} reference candidates. These specifications still require review.` : `${data.results.length} listings · ${data.source}${data.cached ? " · cached" : ""} · ${new Date(data.fetched_at).toLocaleString()}`;
  } catch (error) {notify(error.message, true); $("search-summary").textContent = "Search unavailable. Local references and manual specifications remain available.";}
  finally {$("search-button").disabled = false; $("local-search").disabled = false;}
}
function renderScoreCards(result = null) {
  $("component-results").replaceChildren();
  const gpu = state.profile === "gpu_render" ? "GPU_render" : "GPU_compute";
  const cpu = state.profile === "cpu_render" ? "CPU_render" : "CPU";
  for (const [name, key, description] of [["CPU", cpu, cpu === "CPU_render" ? "Blender scene" : "Cinebench single + multi"], ["GPU", gpu, gpu === "GPU_render" ? "Blender scene" : "Geekbench compute"], ["RAM", "RAM", "Read, write & inverse latency"], ["SSD", "SSD", "Disk Mark · experimental"]]) {
    const value = result?.component_scores?.[key];
    const card = element("div", "component-result"); card.append(element("span", "result-part", name), element("strong", "", formatNumber(value)), element("small", "", description));
    const bar = element("div", "result-bar"); const fill = element("span"); fill.style.width = `${typeof value === "number" ? Math.min(100, value / 3) : 0}%`; bar.append(fill); card.append(bar); $("component-results").append(card);
  }
}
function renderResult(result) {
  $("prediction-section").hidden = false;
  $("total-score").textContent = formatNumber(result.total_performance_score);
  const messages = {EXPERIMENTAL_SCORE: "Reference 100 · recommendation index, not measured whole-PC speed.", UNVERIFIED_CONSTRAINTS: "Score pending: verify compatibility and capacity below.", INFEASIBLE: "This build does not meet the specified requirements.", INSUFFICIENT_PERFORMANCE_DATA: "Score pending: provide the missing component specifications or benchmark conditions.", INCONSISTENT_REFERENCE_SET: "The predictions use different reference sets."};
  const totalInterval = result.total_performance_interval_90;
  const intervalText = totalInterval && Number.isFinite(totalInterval.lower) && Number.isFinite(totalInterval.upper)
    ? ` Experimental 90% plausible interval: ${formatNumber(totalInterval.lower)}–${formatNumber(totalInterval.upper)}.`
    : "";
  $("total-status").textContent = (messages[result.status] || result.status) + intervalText;
  $("result-release").textContent = `${result.model_release} · FIXED REFERENCE 100`;
  $("score-weights").replaceChildren();
  for (const [metric, weight] of Object.entries(result.weights)) $("score-weights").append(element("span", "weight-pill", `${METRICS[metric] || metric} ${Math.round(weight * 100)}%`));
  renderScoreCards(result);
  $("metric-rows").replaceChildren();
  for (const [metric, prediction] of Object.entries(result.component_predictions)) {
    const row = element("tr");
    const status = prediction.status === "EXPERIMENTAL_PREDICTION" ? "Model estimate" : prediction.reason || prediction.status.replaceAll("_", " ").toLowerCase();
    const uncertainty = prediction.uncertainty;
    const predictedValue = uncertainty && Number.isFinite(uncertainty.lower) && Number.isFinite(uncertainty.upper)
      ? `${formatNumber(prediction.value, 2)} (90%: ${formatNumber(uncertainty.lower, 2)}–${formatNumber(uncertainty.upper, 2)})`
      : formatNumber(prediction.value, 2);
    const uncertaintyStatus = uncertainty
      ? `${status} · ${uncertainty.scope || "global"} calibration${Number.isFinite(uncertainty.audit_coverage) ? ` · audit coverage ${Math.round(uncertainty.audit_coverage * 100)}%` : ""}`
      : status;
    [METRICS[metric] || metric, predictedValue, prediction.unit === "source_native_unverified" ? "Source unit unverified" : prediction.unit || "—", formatNumber(result.metric_scores[metric]), uncertaintyStatus].forEach(value => row.append(element("td", "", value)));
    $("metric-rows").append(row);
  }
  if (!Object.keys(result.component_predictions).length) {const row = element("tr"); const cell = element("td", "", "No physical specifications have been supplied."); cell.colSpan = 5; row.append(cell); $("metric-rows").append(row);}
  const notes = [];
  if (result.example_only) notes.push("Illustrative build: these are hypothetical specifications and assumed compatibility, not a measured PC.");
  if (result.unverified_constraints.length) notes.push(`Not yet verified: ${result.unverified_constraints.map(k => CHECKS[k] || k.replace("capacity:", "")).join(", ")}.`);
  if (result.failed_constraints.length) notes.push(`Requirements not met: ${result.failed_constraints.map(k => CHECKS[k] || k.replace("capacity:", "")).join(", ")}.`);
  if (result.missing_weighted_metrics.length) notes.push(`Missing performance inputs: ${result.missing_weighted_metrics.map(k => METRICS[k]).join(", ")}.`);
  if (Number.isFinite(result.equal_weight_sensitivity_score)) notes.push(`Equal-weight sensitivity score: ${formatNumber(result.equal_weight_sensitivity_score)}. The primary score keeps the selected workload weights.`);
  if (Object.keys(result.component_predictions).some(k => k.startsWith("ram_"))) notes.push("RAM target units and host-platform effects remain unverified. SSD and Blender predictions also have high errors; review the evidence table.");
  if (totalInterval) notes.push("The 90% range is an experimental retrospective conformal interval. It is not a guarantee for a new architecture or a changed data distribution.");
  for (const warning of result.warnings) {
    if (warning.includes("outside_training_range")) notes.push("Some specifications are outside the training range. Extrapolation accuracy is not established.");
    if (warning.includes("unseen_category")) notes.push("Some hardware categories were not present in training. Their accuracy is not established.");
  }
  $("prediction-notes").replaceChildren(); const list = element("ul"); [...new Set(notes)].forEach(note => list.append(element("li", "", note))); $("prediction-notes").append(list); $("prediction-notes").hidden = notes.length === 0;
  $("prediction-section").scrollIntoView({behavior: "smooth", block: "start"});
}
function payload() {
  return {profile: state.profile, features: state.features, conditions: state.conditions, available: state.available, required: state.required, compatibility: state.compatibility, selections: state.selections, example_only: state.example_only};
}
async function evaluate() {
  if (pendingPrediction) return;
  pendingPrediction = true; $("evaluate").disabled = true; $("evaluate").textContent = "Evaluating models…"; notify("");
  const revision = buildRevision;
  try {
    const result = await api("predict", {}, payload());
    if (revision === buildRevision) renderResult(result);
    else notify("The build changed while models were evaluating. Evaluate again for the updated specifications.");
  } catch (error) {notify(error.message, true);}
  finally {pendingPrediction = false; $("evaluate").disabled = !state.metadata; $("evaluate").textContent = "Predict performance";}
}
function renderEvidence() {
  $("evidence-rows").replaceChildren();
  for (const evidence of state.metadata.quality_evidence) {
    const row = element("tr");
    [evidence.component, evidence.target, `${formatNumber(evidence.validation_MAPE)}%`, `${formatNumber(evidence.MAPE)}%`, `${evidence.models_min}–${evidence.models_max}`].forEach((value, index) => row.append(element("td", index === 3 && evidence.MAPE > 40 ? "error-high" : "", value)));
    $("evidence-rows").append(row);
  }
}
$("search-form").addEventListener("submit", event => {event.preventDefault(); search();});
$("pool-form").addEventListener("submit", event => {event.preventDefault(); planCandidatePool();});
$("pool-start").addEventListener("click", startCandidatePool);
$("pool-recollect").addEventListener("click", () => startRecollection(currentCandidatePoolId));
$("pool-optimize").addEventListener("click", startOptimization);
for (const id of ["pool-budget", "pool-country", "pool-location", "pool-profile", "pool-condition", "pool-compatibility-policy", "pool-ram", "pool-vram", "pool-storage"]) {
  $(id).addEventListener("input", () => {
    if (id === "pool-country") $("pool-currency").textContent = COUNTRY_CURRENCY[$("pool-country").value || "ca"];
    const previousStillRunning = collectionInProgress || recollectionStarting || refreshStarting || activeOptimizationPool;
    if (activeJob) rememberCancellation({...activeJob});
    recommendationRevision += 1;
    clearTimeout(poolPollTimer); clearTimeout(optimizationPollTimer);
    collectionInProgress = false; recollectionStarting = false; refreshStarting = false; activeOptimizationPool = null;
    activeJob = null; currentRefreshButton = null; latestRefreshReport = null; optimizeAfterRefresh = false;
    lockRefreshButtons(false);
    $("pool-start").disabled = false; $("pool-start").textContent = "Start candidate collection";
    $("pool-plan-button").disabled = false; $("pool-recollect").disabled = false; $("pool-optimize").disabled = false;
    $("pool-status").hidden = true; $("live-activity").hidden = true; updateSearchProgress();
    if (previousStillRunning) notify("The previous job will be cancelled before a new search starts. Completed recommendations remain visible with their original criteria.");
    candidatePoolPlan = null; candidatePoolRequest = null; currentCandidatePoolId = null; $("pool-start").hidden = true; $("pool-recollect").hidden = true; $("pool-optimize").hidden = true; $("pool-plan").hidden = true;
    showResultContext(Boolean(displayedResult)); syncJobUrl();
    setPipelineStage("plan");
  });
}
$("local-search").addEventListener("click", () => search(true));
$("evaluate").addEventListener("click", evaluate);
$("manual-part").addEventListener("click", () => {state.selections[state.active] = {title: "Manual specifications"}; markChanged(); renderParts(); renderRequirements(); $("feature-fields").querySelector("input,select")?.focus();});
$("profile").addEventListener("change", () => {state.profile = $("profile").value; $("profile-description").textContent = PROFILE_TEXT[state.profile]; markChanged(false);});
$("load-example").addEventListener("click", async () => {
  $("load-example").disabled = true;
  try {
    const example = await api("example");
    buildRevision += 1;
    for (const key of ["features", "conditions", "available", "required", "compatibility", "example_only"]) state[key] = example[key];
    state.selections = Object.fromEntries(PARTS.map(part => [part, {title: `Example ${part} · hypothetical specs`}]));
    $("example-label").hidden = false; renderEditor(); renderParts(); renderRequirements(); notify("Example specifications loaded. These do not describe a measured or verified PC.");
    await evaluate();
  } catch (error) {notify(error.message, true);} finally {$("load-example").disabled = false;}
});
$("clear-build").addEventListener("click", () => {state.features = {}; state.conditions = {gpu_compute: {context: "OpenCL"}}; state.available = {}; state.selections = {}; markChanged(); renderEditor(); renderParts(); renderRequirements();});
$("export-build").addEventListener("click", event => {event.preventDefault(); const url = URL.createObjectURL(new Blob([JSON.stringify(payload(), null, 2)], {type: "application/json"})); const link = element("a"); link.href = url; link.download = "partscope-build.json"; link.click(); URL.revokeObjectURL(url);});
async function initialize(attempt = 0) {
  if (!pendingCancellation) {
    try {
      const job = JSON.parse(sessionStorage.getItem("pc-pending-cancellation") || "null");
      if (job && POOL_ID_PATTERN.test(job.poolId) && ["collection", "optimization"].includes(job.stage)) pendingCancellation = job;
    } catch {}
  }
  const initialRevision = recommendationRevision;
  renderParts(); renderRequirements(); renderScoreCards();
  try {
    const [health, metadata] = await Promise.all([api("health"), api("model")]);
    commercialFallbackAvailable = Boolean(health.commercial_search_configured);
    refreshDiscovery = health.refresh_discovery || null;
    state.metadata = metadata; state.conditions = {gpu_compute: {context: "OpenCL"}};
    $("profile").replaceChildren(...metadata.profiles.map(profile => new Option(profile.label, profile.id)));
    $("pool-profile").replaceChildren(...metadata.profiles.map(profile => new Option(PROFILE_LABELS[profile.id] || profile.label, profile.id)));
    $("pool-profile").value = "balanced_compute";
    $("profile").disabled = false; $("profile-description").textContent = PROFILE_TEXT[state.profile]; $("evaluate").disabled = false;
    $("status-dot").className = "status-dot online";
    $("service-status").textContent = "Ready";
    $("service-status").title = `${metadata.model_count} models ready${health.search_configured ? ` · ${health.search_provider || "live search"} enabled` : " · local specs available"}`;
    renderEditor(); renderEvidence();
    const parameters = new URLSearchParams(window.location.search);
    const savedPool = parameters.get("pool"), savedJob = parameters.get("job");
    const savedStage = parameters.get("stage") === "optimization" ? "optimization" : "collection";
    if (savedPool && POOL_ID_PATTERN.test(savedPool)) {
      try {
        const [result, poolStatus] = await Promise.all([
          api("pool_optimization_result", {pool_id: savedPool}),
          api("pool_status", {pool_id: savedPool}).catch(() => null)
        ]);
        if (initialRevision !== recommendationRevision) return;
        currentCandidatePoolId = result.pool_id || savedPool;
        latestRefreshReport = poolStatus?.refresh_only ? poolStatus : null;
        workingRequest = result.request || poolStatus?.request || {budget: result.budget, currency: result.currency, profile: result.profile};
        restoreRequestControls(workingRequest);
        $("pool-optimize").hidden = false;
        renderOptimizationResult(result);
        notify("");
      } catch {
        if (initialRevision === recommendationRevision && !savedJob) notify("Saved results could not be loaded. Start a new search to continue.", true);
      }
    }
    if (savedJob && POOL_ID_PATTERN.test(savedJob)) {
      try {
        const jobStatus = await api(savedStage === "optimization" ? "pool_optimization_status" : "pool_status", {pool_id: savedJob});
        if (initialRevision !== recommendationRevision) return;
        if (jobStatus.request) {workingRequest = jobStatus.request; restoreRequestControls(workingRequest);}
        beginActiveJob(savedJob, savedStage, workingRequest);
        if (savedStage === "optimization") {activeOptimizationPool = savedJob; pollOptimization(savedJob, initialRevision);}
        else {collectionInProgress = true; refreshStarting = Boolean(jobStatus.refresh_only); optimizeAfterRefresh = refreshStarting; pollCandidatePool(savedJob, initialRevision);}
        notify("Resuming the existing job. Checking its status does not start a new product search.");
      } catch (error) {
        if (initialRevision !== recommendationRevision) return;
        beginActiveJob(savedJob, savedStage, workingRequest);
        showPollingRecovery(savedJob, savedStage, initialRevision, error, POLL_RETRY_DELAYS.length);
      }
    }
    if (!pendingStart) {
      try {
        const record = JSON.parse(sessionStorage.getItem("pc-pending-start") || "null");
        if (record && ["pool_create", "pool_recollect", "pool_refresh", "pool_optimize"].includes(record.action) && typeof record.key === "string" && record.params && record.payload) pendingStart = record;
      } catch {}
    }
    if (pendingStart && !activeJob) showPendingStartRecovery();
  } catch (error) {
    if (attempt < 5) {$("service-status").textContent = "Waiting for the prediction models…"; setTimeout(() => initialize(attempt + 1), 1500);}
    else {$("status-dot").className = "status-dot offline"; $("service-status").textContent = "Prediction service unavailable"; notify(error.message, true);}
  }
}
initialize();
