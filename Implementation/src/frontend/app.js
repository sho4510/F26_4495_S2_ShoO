"use strict";

const $ = (id) => document.getElementById(id);
const PARTS = ["CPU", "GPU", "RAM", "SSD", "HDD"];
const PART_NAMES = {CPU: "Processor", GPU: "Graphics card", RAM: "Memory", SSD: "Solid-state drive", HDD: "Hard drive"};
const CAPACITIES = {ram_gb: "Memory", vram_gb: "GPU memory", storage_gb: "Storage"};
const CHECKS = {socket: "CPU socket / BIOS", memory: "Memory compatibility", pcie: "PCIe / M.2 support", case_fit: "Case / physical fit", psu: "Power supply / cables", cooling: "Cooling capacity"};
const METRICS = {cpu_single: "CPU · Cinebench single", cpu_multi: "CPU · Cinebench multi", cpu_render: "CPU · Blender scene", gpu_compute: "GPU · Geekbench compute", gpu_render: "GPU · Blender scene", ram_read: "RAM · read", ram_write: "RAM · write", ram_latency: "RAM · latency", ssd_diskmark: "SSD · Disk Mark", hdd_diskmark: "HDD · Disk Mark"};
const PROFILE_TEXT = {balanced_compute: "CPU and GPU compute, equally weighted. Memory and storage capacity are prerequisites.", cpu_compute: "CPU single-thread and multi-thread performance. This is not a universal application score.", cpu_render: "CPU Cycles rendering for the selected Blender scene and software conditions.", gpu_render: "GPU Cycles rendering for the selected scene. Current model errors are high.", full_components_experimental: "An experimental index including RAM and SSD performance. These predictions have important limitations."};
const COUNTRY_CURRENCY = {ca: "CAD", us: "USD", jp: "JPY"};
const state = {metadata: null, active: "GPU", features: {}, conditions: {}, available: {}, required: {ram_gb: 16, vram_gb: 0, storage_gb: 500}, compatibility: Object.fromEntries(Object.keys(CHECKS).map(k => [k, null])), selections: {}, example_only: false, profile: "balanced_compute"};
let pendingPrediction = false;
let buildRevision = 0;
let candidatePoolPlan = null;
let candidatePoolRequest = null;
let poolPollTimer = null;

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
async function api(action, params = {}, payload = null) {
  const url = new URL("api.php", window.location.href);
  url.searchParams.set("action", action);
  Object.entries(params).forEach(([key, value]) => url.searchParams.set(key, value));
  const response = await fetch(url, payload === null ? {headers: {Accept: "application/json"}} : {method: "POST", headers: {"Content-Type": "application/json", Accept: "application/json"}, body: JSON.stringify(payload)});
  let data;
  try { data = await response.json(); } catch { throw new Error("The service returned an unreadable response."); }
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(x => x.msg).join("; ") : data.detail;
    throw new Error(data.error?.message || detail || "The request could not be completed.");
  }
  return data;
}
function notify(message, error = false) {
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
  $("notice").hidden = !message;
}
function candidatePoolPayload() {
  const value = id => $(id).value.trim();
  const request = {budget: Number(value("pool-budget")), minimums: {}};
  if (value("pool-country")) request.country = value("pool-country");
  if (value("pool-location")) request.location = value("pool-location");
  if (value("pool-profile")) request.profile = value("pool-profile");
  if (value("pool-condition")) request.condition = value("pool-condition");
  for (const [id, key] of [["pool-ram", "ram_gb"], ["pool-vram", "vram_gb"], ["pool-storage", "storage_gb"]]) {
    if (value(id)) request.minimums[key] = Number(value(id));
  }
  return request;
}
function renderPoolPlan(plan) {
  candidatePoolPlan = plan;
  const box = $("pool-plan"); box.replaceChildren(); box.hidden = false;
  box.append(
    element("strong", "", `${plan.estimated_max_serpapi_calls} maximum SerpAPI search calls`),
    element("p", "", plan.call_explanation),
    element("p", "", `${plan.required_components.join(", ")} · ${plan.request.currency} · ${plan.request.profile} · ${plan.request.condition}`),
    element("small", "", plan.scope_note)
  );
  $("pool-currency").textContent = plan.request.currency;
  $("pool-start").hidden = false;
}
function renderPoolStatus(data) {
  const box = $("pool-status"); box.replaceChildren(); box.hidden = false;
  const progress = data.progress || {completed_searches: 0, total_searches: 0};
  const calls = data.api_calls || {};
  const attempts = calls.provider_request_attempts ?? Math.max(0, (calls.completed_search_requests || 0) - (calls.cache_hits || 0));
  const successful = calls.successful_new_calls ?? Math.max(0, attempts - (data.errors?.length || 0));
  const failed = calls.failed_provider_calls ?? (data.errors?.length || 0);
  box.append(
    element("strong", "", `${data.status} · ${progress.completed_searches}/${progress.total_searches} searches`),
    element("p", "", `SerpAPI attempts: ${attempts}; successful: ${successful}; failed: ${failed}; cache hits: ${calls.cache_hits || 0}; maximum planned: ${calls.estimated_max_serpapi_calls || 16}.`)
  );
  if (data.candidate_total !== undefined) {
    const counts = Object.entries(data.candidate_counts || {}).map(([part, count]) => `${part} ${count}`).join(" · ");
    box.append(element("p", "", `${data.candidate_total} normalized candidates · ${counts}`));
  }
  if (data.next_step) box.append(element("small", "", data.next_step));
  if (data.errors?.length) {
    const list = element("ul", "pool-errors");
    data.errors.forEach(error => list.append(element("li", "", `${error.component} band ${error.band}: ${error.code.replaceAll("_", " ").toLowerCase()}`)));
    box.append(element("small", "error-text", `${data.errors.length} searches reported errors. Provider attempts can consume quota even when they fail.`), list);
  }
}
async function pollCandidatePool(poolId) {
  clearTimeout(poolPollTimer);
  try {
    const status = await api("pool_status", {pool_id: poolId});
    renderPoolStatus(status);
    if (["QUEUED", "COLLECTING"].includes(status.status)) poolPollTimer = setTimeout(() => pollCandidatePool(poolId), 1500);
    else {
      $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
      $("pool-start").textContent = status.status === "PARTIAL" ? "Retry failed searches using cache" : "Collect again";
    }
  } catch (error) {
    renderPoolStatus({status: "ERROR", progress: {}, api_calls: {}, errors: [{message: error.message}]});
    $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
  }
}
async function planCandidatePool() {
  $("pool-plan-button").disabled = true; $("pool-start").hidden = true;
  try {candidatePoolRequest = candidatePoolPayload(); renderPoolPlan(await api("pool_plan", {}, candidatePoolRequest));}
  catch (error) {notify(error.message, true); candidatePoolPlan = null; candidatePoolRequest = null;}
  finally {$("pool-plan-button").disabled = false;}
}
async function startCandidatePool() {
  if (!candidatePoolPlan || !candidatePoolRequest) return;
  $("pool-start").textContent = "Collecting candidates…";
  $("pool-start").disabled = true; $("pool-plan-button").disabled = true;
  try {
    const job = await api("pool_create", {}, candidatePoolRequest);
    renderPoolStatus(job); pollCandidatePool(job.pool_id);
  } catch (error) {
    notify(error.message, true); $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
  }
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
    if (!local) card.append(element("div", "product-price", item.price !== null ? money(item.price, item.currency) : item.price_text));
    const match = local ? {candidate: item, status: "REVIEW_REFERENCE"} : item.specification_match;
    const message = match?.candidate ? `Reference: ${match.candidate.name}` : match?.status === "SYSTEM_OR_BUNDLE" ? "System or bundle · review the listing" : "Specifications needed";
    card.append(element("div", "match-status", message));
    if (!local && safeLink(item.url)) {
      const link = element("a", "product-link", "View listing ↗"); link.href = safeLink(item.url); link.target = "_blank"; link.rel = "noopener noreferrer"; card.append(link);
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
  $("search-summary").textContent = local ? "Finding local reference specifications…" : "Searching live product listings…";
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
  $("total-score").textContent = formatNumber(result.total_performance_score);
  const messages = {EXPERIMENTAL_SCORE: "Reference 100 · recommendation index, not measured whole-PC speed.", UNVERIFIED_CONSTRAINTS: "Score pending: verify compatibility and capacity below.", INFEASIBLE: "This build does not meet the specified requirements.", INSUFFICIENT_PERFORMANCE_DATA: "Score pending: provide the missing component specifications or benchmark conditions.", INCONSISTENT_REFERENCE_SET: "The predictions use different reference sets."};
  $("total-status").textContent = messages[result.status] || result.status;
  $("result-release").textContent = `${result.model_release} · FIXED REFERENCE 100`;
  $("score-weights").replaceChildren();
  for (const [metric, weight] of Object.entries(result.weights)) $("score-weights").append(element("span", "weight-pill", `${METRICS[metric] || metric} ${Math.round(weight * 100)}%`));
  renderScoreCards(result);
  $("metric-rows").replaceChildren();
  for (const [metric, prediction] of Object.entries(result.component_predictions)) {
    const row = element("tr");
    const status = prediction.status === "EXPERIMENTAL_PREDICTION" ? "Model estimate" : prediction.reason || prediction.status.replaceAll("_", " ").toLowerCase();
    [METRICS[metric] || metric, formatNumber(prediction.value, 2), prediction.unit === "source_native_unverified" ? "Source unit unverified" : prediction.unit || "—", formatNumber(result.metric_scores[metric]), status].forEach(value => row.append(element("td", "", value)));
    $("metric-rows").append(row);
  }
  if (!Object.keys(result.component_predictions).length) {const row = element("tr"); const cell = element("td", "", "No physical specifications have been supplied."); cell.colSpan = 5; row.append(cell); $("metric-rows").append(row);}
  const notes = [];
  if (result.example_only) notes.push("Illustrative build: these are hypothetical specifications and assumed compatibility, not a measured PC.");
  if (result.unverified_constraints.length) notes.push(`Not yet verified: ${result.unverified_constraints.map(k => CHECKS[k] || k.replace("capacity:", "")).join(", ")}.`);
  if (result.failed_constraints.length) notes.push(`Requirements not met: ${result.failed_constraints.map(k => CHECKS[k] || k.replace("capacity:", "")).join(", ")}.`);
  if (result.missing_weighted_metrics.length) notes.push(`Missing performance inputs: ${result.missing_weighted_metrics.map(k => METRICS[k]).join(", ")}.`);
  if (Object.keys(result.component_predictions).some(k => k.startsWith("ram_"))) notes.push("RAM target units and host-platform effects remain unverified. SSD and Blender predictions also have high errors; review the evidence table.");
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
for (const id of ["pool-budget", "pool-country", "pool-location", "pool-profile", "pool-condition", "pool-ram", "pool-vram", "pool-storage"]) {
  $(id).addEventListener("input", () => {
    if (id === "pool-country") $("pool-currency").textContent = COUNTRY_CURRENCY[$("pool-country").value || "ca"];
    candidatePoolPlan = null; candidatePoolRequest = null; $("pool-start").hidden = true; $("pool-plan").hidden = true;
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
  renderParts(); renderRequirements(); renderScoreCards();
  try {
    const [health, metadata] = await Promise.all([api("health"), api("model")]);
    state.metadata = metadata; state.conditions = {gpu_compute: {context: "OpenCL"}};
    $("profile").replaceChildren(...metadata.profiles.map(profile => new Option(profile.label, profile.id)));
    $("pool-profile").replaceChildren(new Option("Default · Balanced compute", ""), ...metadata.profiles.map(profile => new Option(profile.label, profile.id)));
    $("profile").disabled = false; $("profile-description").textContent = PROFILE_TEXT[state.profile]; $("evaluate").disabled = false;
    $("status-dot").className = "status-dot online";
    $("service-status").textContent = `${metadata.model_count} models ready${health.search_configured ? " · live search enabled" : " · local specs available"}`;
    renderEditor(); renderEvidence();
  } catch (error) {
    if (attempt < 5) {$("service-status").textContent = "Waiting for the prediction models…"; setTimeout(() => initialize(attempt + 1), 1500);}
    else {$("status-dot").className = "status-dot offline"; $("service-status").textContent = "Prediction service unavailable"; notify(error.message, true);}
  }
}
initialize();
