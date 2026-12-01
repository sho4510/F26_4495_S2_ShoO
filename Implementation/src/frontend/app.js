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
let optimizationPollTimer = null;
let currentCandidatePoolId = null;
let recollectionStarting = false;
let refreshStarting = false;
let optimizeAfterRefresh = false;
let latestRefreshReport = null;
let commercialFallbackAvailable = false;
const PIPELINE_STAGES = ["plan", "collect", "verify", "optimize", "recommend"];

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
function setPipelineStage(stage, stateName = "active") {
  const activeIndex = PIPELINE_STAGES.indexOf(stage);
  PIPELINE_STAGES.forEach((name, index) => {
    const node = $(`pipeline-${name}`);
    node.className = index < activeIndex ? "done" : index === activeIndex ? stateName : "";
  });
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
  const maximumCalls = plan.estimated_max_provider_calls ?? plan.estimated_max_serpapi_calls ?? 16;
  const local = plan.provider_mode === "local";
  box.append(
    element("strong", "", local ? "Local inventory searches; page fallback may use ScraperAPI credits" : `${maximumCalls} maximum ${plan.provider_name || "provider"} calls`),
    element("p", "", plan.call_explanation),
    element("p", "", `${plan.required_components.join(", ")} · ${plan.request.currency} · ${plan.request.profile} · ${plan.request.condition}`),
    element("small", "", plan.scope_note)
  );
  $("pool-currency").textContent = plan.request.currency;
  $("pool-start").hidden = false;
  setPipelineStage("collect");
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
  box.append(
    element("strong", "", data.refresh_only ? `${data.status} · checking component information` : `${data.status} · ${progress.completed_searches}/${progress.total_searches} searches`),
    element("p", "", local
      ? `${providerName}: local lookups ${calls.completed_search_requests || 0}; commercial search calls 0. Product-page fallback may use ScraperAPI credits if configured.`
      : `${providerName} attempts: ${attempts}; successful: ${successful}; failed: ${failed}; cache hits: ${calls.cache_hits || 0}; maximum planned: ${maximumCalls}.`)
  );
  if (data.candidate_total !== undefined) {
    const counts = Object.entries(data.candidate_counts || {}).map(([part, count]) => `${part} ${count}`).join(" · ");
    box.append(element("p", "", `${data.candidate_total} normalized candidates · ${counts}`));
    box.append(element("p", "", `Product details: ${calls.product_detail_requests || 0} requests · ${calls.product_detail_calls || 0} new calls · ${calls.product_detail_cache_hits || 0} cache hits.`));
    box.append(element("p", "", `CPU-aware compatibility searches: ${calls.dependency_search_requests || 0} requests · ${calls.dependency_search_cache_hits || 0} cache hits · ${calls.dependency_search_failures || 0} failed.`));
    const scraper = data.scraper || {};
    box.append(element("p", "", `Product pages: ${scraper.attempts || 0} attempted · ${scraper.successes || 0} identity-verified · ${scraper.fields_added || 0} specification fields added · ${scraper.price_updates || 0} prices checked · ${scraper.cache_hits || 0} cache hits.`));
  }
  if (data.next_step) box.append(element("small", "", data.next_step));
  if (data.ea_readiness) {
    const readiness = data.ea_readiness;
    box.append(element("strong", readiness.ready ? "" : "error-text", readiness.ready ? "EA preflight passed" : `EA preflight needs more data: ${readiness.missing_components.join(", ")}`));
    const list = element("ul", "pool-errors");
    Object.entries(readiness.components || {}).forEach(([component, details]) => {
      const missing = (details.most_common_missing_requirements || []).slice(0, 5).map(row => `${row.field} (${row.count})`).join(", ");
      list.append(element("li", "", `${component}: ${details.eligible}/${details.collected} usable${missing ? ` · missing ${missing}` : ""}`));
    });
    box.append(list);
    if (!readiness.ready && Number(data.retry_round || 0) === 0) {
      box.append(element("small", "", commercialFallbackAvailable ? "The system will automatically search missing categories with SearchAPI, up to 2 requests per category." : "The system will automatically run one additional local search for missing categories."));
    } else if (!readiness.ready && data.recollection_available === false) {
      box.append(element("small", "error-text", "The two targeted recollection rounds are complete. The remaining fields require another specification source or manual review."));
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
  if (data.refresh_only && data.refresh_report?.length) {
    const list = element("ul", "pool-errors");
    data.refresh_report.slice(0, 40).forEach(row => list.append(element("li", "", `${row.component}: ${row.status.replaceAll("_", " ").toLowerCase()} · ${row.message}`)));
    box.append(element("strong", "", "Refresh results"), list);
  }
}
function refreshButton(buildId = null) {
  const button = element("button", "button secondary", "Collect missing information again");
  button.type = "button";
  button.addEventListener("click", () => startInformationRefresh(buildId, button));
  return button;
}
function renderOptimizationResult(result) {
  const box = $("optimization-results"); box.replaceChildren(); box.hidden = false;
  box.append(
    element("h3", "", result.status === "COMPLETED" ? "Pareto PC candidates — review required" : "No recommendation yet"),
    element("p", "", `${result.evaluated_unique_builds || 0} unique builds evaluated · ${result.compatible_builds_found || 0} passed modeled checks within budget · ${result.pareto_builds_found || 0} Pareto builds.`)
  );
  if (latestRefreshReport) {
    const rows = latestRefreshReport.refresh_report || [];
    const summary = element("p", "", `Last refresh: ${latestRefreshReport.scraper?.price_updates || 0} direct prices checked; ${latestRefreshReport.commercial_fallback?.matched_products || 0} exact commercial matches; ${latestRefreshReport.api_calls?.provider_request_attempts || 0} commercial attempts. Review remaining price, stock and compatibility warnings.`);
    box.append(summary);
    if (rows.length) {
      const details = element("details"); details.append(element("summary", "", "Show refresh details"));
      const list = element("ul", "pool-errors");
      rows.slice(0, 40).forEach(row => list.append(element("li", "", `${row.component}: ${row.status.replaceAll("_", " ").toLowerCase()} · ${row.message}`)));
      details.append(list); box.append(details);
    }
  }
  if (!result.recommendations?.length) {
    setPipelineStage("recommend", "error");
    const missing = result.diagnostics?.most_common_missing_fields || [];
    const failures = result.diagnostics?.most_common_failures || [];
    const failureNames = new Set(failures.map(row => row.check));
    let reason = "No build passed every compatibility, capacity, budget, and performance requirement.";
    if (result.status === "BLOCKED_MISSING_COMPONENT_CANDIDATES") {
      reason = `Missing priced candidates: ${(result.missing_components || []).join(", ")}.`;
    } else if (failureNames.has("socket.cpu_motherboard")) {
      reason = "No compatible build: the available CPU and motherboard sockets do not match.";
    } else if (failureNames.has("socket.cpu_support")) {
      reason = "No compatible build: motherboard CPU/BIOS support could not be confirmed.";
    } else if (failureNames.has("cooling.socket")) {
      reason = "No compatible build: the available CPU cooler does not support the selected CPU socket.";
    }
    box.append(element("p", "error-text", reason));
    if (missing.length) box.append(element("p", "", `Most common missing specifications: ${missing.slice(0, 6).map(x => `${x.field} (${x.count})`).join(" · ")}`));
    if (failures.length) box.append(element("p", "", `Most common incompatibilities: ${failures.slice(0, 6).map(x => `${x.check} (${x.count})`).join(" · ")}`));
    const socketExample = (result.diagnostics?.failure_examples || []).find(row => row.check === "socket.cpu_motherboard");
    if (socketExample?.evidence) {
      const cpuSocket = socketExample.evidence["CPU.socket"] || "unknown";
      const boardSocket = socketExample.evidence["Motherboard.socket"] || "unknown";
      box.append(element("p", "", `Example: CPU socket ${cpuSocket}; motherboard socket ${boardSocket}.`));
    }
    box.append(refreshButton(), element("small", "", commercialFallbackAvailable ? "Checks direct pages first; if information is missing, up to 16 SearchAPI requests may be used." : "Checks direct pages. Configure SEARCHAPI_KEY to allow commercial fallback when information is missing."));
    return;
  }
  setPipelineStage("recommend", "done");
  const highlightLabels = Object.fromEntries(Object.entries(result.highlights || {}).map(([label, id]) => [id, label.replaceAll("_", " ")]));
  const grid = element("div", "recommendation-grid");
  result.recommendations.forEach((build, index) => {
    const card = element("article", "recommendation-card");
    card.append(
      element("small", "", highlightLabels[build.build_id] || `Pareto option ${index + 1}`),
      element("h4", "", `${money(build.total_price, build.currency)} · score ${formatNumber(build.performance_score)}`),
      element("p", "", build.performance_interval_90 ? `Experimental 90% range: ${formatNumber(build.performance_interval_90.lower)}–${formatNumber(build.performance_interval_90.upper)}` : "Prediction range unavailable"),
      element("p", "", `Equal-weight sensitivity: ${formatNumber(build.equal_weight_sensitivity_score)}`)
    );
    const parts = element("ul", "recommendation-parts");
    Object.entries(build.parts).forEach(([component, part]) => {
      const observed = part.price_observed_at ? `price ${part.price_status || "unknown"} · recorded ${new Date(part.price_observed_at).toLocaleDateString()}` : "price date unknown";
      const id = part.identifiers?.mpn || part.identifiers?.model;
      const item = element("li", "", `${component}: ${part.name}${id ? ` (${id})` : ""} · ${money(part.price, build.currency)} · ${observed} · stock ${part.availability || "unknown"} · condition ${part.condition || "unknown"}`);
      if (safeLink(part.url)) {const link = element("a", "product-link", " View source"); link.href = safeLink(part.url); link.target = "_blank"; link.rel = "noopener noreferrer"; item.append(link);}
      parts.append(item);
    });
    card.append(parts);
    if (build.verification?.warnings?.length) {
      const warnings = element("ul", "pool-errors");
      build.verification.warnings.forEach(warning => warnings.append(element("li", "", warning)));
      card.append(element("strong", "error-text", "Compatibility needs manual review"), warnings);
    }
    card.append(refreshButton(build.build_id), element("small", "", commercialFallbackAvailable ? "Checks direct pages first; configured ScraperAPI and up to 16 SearchAPI requests may be used for missing information." : "Checks direct pages; configured ScraperAPI may be used for blocked pages."));
    grid.append(card);
  });
  box.append(grid, element("small", "", "NSGA-II recommendations use cached prices and predicted performance. Recheck merchant availability before purchase."));
}
async function pollOptimization(poolId) {
  clearTimeout(optimizationPollTimer);
  try {
    const status = await api("pool_optimization_status", {pool_id: poolId});
    const box = $("pool-status"); box.replaceChildren(); box.hidden = false;
    box.append(element("strong", "", status.status), element("p", "", status.status === "OPTIMIZING" ? "NSGA-II is generating and verifying PC builds…" : `${status.evaluated_unique_builds || 0} unique builds evaluated.`));
    if (["QUEUED", "OPTIMIZING"].includes(status.status)) {
      setPipelineStage("optimize");
      optimizationPollTimer = setTimeout(() => pollOptimization(poolId), 1500);
    } else if (status.result_available) {
      const result = await api("pool_optimization_result", {pool_id: poolId});
      renderOptimizationResult(result); $("pool-optimize").disabled = false; $("pool-optimize").textContent = "Run optimization again";
    } else {
      setPipelineStage("optimize", "error");
      throw new Error(status.message || "The optimizer did not produce a result.");
    }
  } catch (error) {notify(error.message, true); setPipelineStage("optimize", "error"); $("pool-optimize").disabled = false; $("pool-optimize").textContent = "Try optimization again"; if (currentCandidatePoolId) $("pool-status").append(refreshButton());}
}
async function startOptimization() {
  if (!currentCandidatePoolId) return;
  $("pool-optimize").disabled = true; $("pool-optimize").textContent = "Optimizing builds…";
  $("optimization-results").hidden = true;
  setPipelineStage("optimize");
  try {await api("pool_optimize", {pool_id: currentCandidatePoolId}, {}); pollOptimization(currentCandidatePoolId);}
  catch (error) {notify(error.message, true); setPipelineStage("optimize", "error"); $("pool-optimize").disabled = false; $("pool-optimize").textContent = "Generate and optimize verified builds"; if (currentCandidatePoolId) $("pool-status").append(refreshButton());}
}
async function startRecollection(poolId, automatic = false) {
  if (!poolId || recollectionStarting) return;
  recollectionStarting = true;
  $("pool-recollect").disabled = true;
  $("pool-recollect").textContent = "Collecting missing parts…";
  $("pool-optimize").hidden = true;
  setPipelineStage("collect");
  try {
    const job = await api("pool_recollect", {pool_id: poolId}, {});
    currentCandidatePoolId = job.pool_id;
    $("optimization-results").hidden = true;
    renderPoolStatus(job);
    if (automatic) notify(`Additional collection started for ${job.recollection.target_components.join(", ")}. Up to ${job.recollection.estimated_max_provider_calls} external provider calls are planned.`);
    pollCandidatePool(job.pool_id);
  } catch (error) {
    notify(error.message, true);
    setPipelineStage("verify", "error");
    $("pool-recollect").hidden = false;
  } finally {
    recollectionStarting = false;
    $("pool-recollect").disabled = false;
    $("pool-recollect").textContent = "Collect missing parts again";
  }
}
async function startInformationRefresh(buildId = null, button = null) {
  if (!currentCandidatePoolId || refreshStarting) return;
  refreshStarting = true;
  if (button) {button.disabled = true; button.textContent = "Checking product pages…";}
  try {
    const job = await api("pool_refresh", {pool_id: currentCandidatePoolId}, buildId ? {build_id: buildId} : {});
    currentCandidatePoolId = job.pool_id;
    optimizeAfterRefresh = true;
    latestRefreshReport = null;
    $("optimization-results").hidden = true;
    $("pool-optimize").hidden = true;
    setPipelineStage("collect");
    renderPoolStatus(job);
    notify(job.refresh.commercial_enabled ? `Checking direct pages first; configured ScraperAPI and up to ${job.refresh.commercial_api_calls_max} SearchAPI requests may be used.` : "Checking direct pages; configured ScraperAPI may be used for blocked pages.");
    pollCandidatePool(job.pool_id);
  } catch (error) {
    notify(error.message, true);
    if (button) {button.disabled = false; button.textContent = "Collect missing information again";}
  } finally {refreshStarting = false;}
}
async function pollCandidatePool(poolId) {
  clearTimeout(poolPollTimer);
  try {
    const status = await api("pool_status", {pool_id: poolId});
    renderPoolStatus(status);
    if (["QUEUED", "COLLECTING"].includes(status.status)) poolPollTimer = setTimeout(() => pollCandidatePool(poolId), 1500);
    else if (["COLLECTED", "PARTIAL"].includes(status.status)) {
      $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
      $("pool-start").textContent = status.status === "PARTIAL" ? "Retry failed searches using cache" : "Collect again";
      currentCandidatePoolId = poolId;
      const readiness = status.ea_readiness;
      if (status.refresh_only) latestRefreshReport = status;
      if (readiness?.ready) {
        $("pool-optimize").hidden = false;
        $("pool-recollect").hidden = true;
        setPipelineStage("verify", "done");
        if (status.refresh_only && optimizeAfterRefresh) {optimizeAfterRefresh = false; await startOptimization();}
      } else {
        $("pool-optimize").hidden = true;
        $("pool-recollect").hidden = status.refresh_only || status.recollection_available === false;
        setPipelineStage("verify", "error");
        if (readiness && !status.refresh_only && Number(status.retry_round || 0) === 0) {
          await startRecollection(poolId, true);
        }
        if (status.refresh_only) {optimizeAfterRefresh = false; $("pool-status").append(refreshButton());}
      }
    } else {
      throw new Error(status.message || `Candidate collection stopped with status ${status.status}.`);
    }
  } catch (error) {
    renderPoolStatus({status: "ERROR", progress: {}, api_calls: {}, errors: [{component: "Pipeline", stage: "status", message: error.message}]});
    setPipelineStage("collect", "error");
    $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
    if (currentCandidatePoolId) $("pool-status").append(refreshButton());
  }
}
async function planCandidatePool() {
  $("pool-plan-button").disabled = true; $("pool-start").hidden = true;
  try {candidatePoolRequest = candidatePoolPayload(); renderPoolPlan(await api("pool_plan", {}, candidatePoolRequest));}
  catch (error) {notify(error.message, true); setPipelineStage("plan", "error"); candidatePoolPlan = null; candidatePoolRequest = null;}
  finally {$("pool-plan-button").disabled = false;}
}
async function startCandidatePool() {
  if (!candidatePoolPlan || !candidatePoolRequest) return;
  latestRefreshReport = null; optimizeAfterRefresh = false;
  $("pool-start").textContent = "Collecting candidates…";
  $("pool-start").disabled = true; $("pool-plan-button").disabled = true;
  setPipelineStage("collect");
  try {
    const job = await api("pool_create", {}, candidatePoolRequest);
    currentCandidatePoolId = job.pool_id; $("pool-optimize").hidden = true; $("pool-recollect").hidden = true; $("optimization-results").hidden = true;
    renderPoolStatus(job); pollCandidatePool(job.pool_id);
  } catch (error) {
    notify(error.message, true); setPipelineStage("collect", "error"); $("pool-start").disabled = false; $("pool-plan-button").disabled = false;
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
    if (!local) card.append(element("div", "product-price", item.currency_source === "market_inferred_unverified" ? `${item.price_text} · currency unverified` : item.price !== null ? money(item.price, item.currency) : item.price_text));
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
for (const id of ["pool-budget", "pool-country", "pool-location", "pool-profile", "pool-condition", "pool-ram", "pool-vram", "pool-storage"]) {
  $(id).addEventListener("input", () => {
    if (id === "pool-country") $("pool-currency").textContent = COUNTRY_CURRENCY[$("pool-country").value || "ca"];
    candidatePoolPlan = null; candidatePoolRequest = null; currentCandidatePoolId = null; $("pool-start").hidden = true; $("pool-recollect").hidden = true; $("pool-optimize").hidden = true; $("pool-plan").hidden = true; $("optimization-results").hidden = true;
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
  renderParts(); renderRequirements(); renderScoreCards();
  try {
    const [health, metadata] = await Promise.all([api("health"), api("model")]);
    commercialFallbackAvailable = Boolean(health.commercial_search_configured);
    state.metadata = metadata; state.conditions = {gpu_compute: {context: "OpenCL"}};
    $("profile").replaceChildren(...metadata.profiles.map(profile => new Option(profile.label, profile.id)));
    $("pool-profile").replaceChildren(new Option("Default · Balanced compute", ""), ...metadata.profiles.map(profile => new Option(profile.label, profile.id)));
    $("profile").disabled = false; $("profile-description").textContent = PROFILE_TEXT[state.profile]; $("evaluate").disabled = false;
    $("status-dot").className = "status-dot online";
    $("service-status").textContent = `${metadata.model_count} models ready${health.search_configured ? ` · ${health.search_provider || "live search"} enabled` : " · local specs available"}`;
    renderEditor(); renderEvidence();
  } catch (error) {
    if (attempt < 5) {$("service-status").textContent = "Waiting for the prediction models…"; setTimeout(() => initialize(attempt + 1), 1500);}
    else {$("status-dot").className = "status-dot offline"; $("service-status").textContent = "Prediction service unavailable"; notify(error.message, true);}
  }
}
initialize();
