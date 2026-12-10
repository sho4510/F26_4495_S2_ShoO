<?php
declare(strict_types=1);
require __DIR__ . '/pin_gate.php';
pin_gate(false);
header('Content-Type: text/html; charset=utf-8');
header("Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' https: data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'");
header('X-Content-Type-Options: nosniff');
?>
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PC build finder</title>
  <link rel="stylesheet" href="styles.css?v=<?= filemtime(__DIR__ . '/styles.css') ?>">
  <script src="app.js?v=<?= filemtime(__DIR__ . '/app.js') ?>" defer></script>
</head>
<body>
<header>
  <strong>PC build finder</strong>
  <span class="service-status"><span id="status-dot" class="status-dot"></span><span id="service-status">Loading models…</span></span>
</header>
<main>
  <section class="intro">
    <div><h1>Find your next PC</h1><p>Set a budget. Compare complete build recommendations.</p></div>
  </section>

  <section class="panel pool-panel">
    <div class="section-heading"><h2>Your budget and usage</h2><span id="pool-currency" aria-label="Budget currency">CAD</span></div>
    <form id="pool-form" class="pool-form">
      <label>Total budget<input id="pool-budget" type="number" min="1" step="1" placeholder="2000" required></label>
      <label>Country<select id="pool-country"><option value="ca">Canada</option><option value="us">United States</option><option value="jp">Japan</option></select></label>
      <label>What will you use it for?<select id="pool-profile"><option value="balanced_compute">Balanced compute</option></select></label>
      <button type="submit" class="button primary" id="pool-plan-button">Find recommendations</button>
    </form>
    <p class="flow-note">One click runs the bounded online search, checks compatibility, and compares the best builds. No second start button is needed.</p>
    <details class="pool-minimums">
      <summary>More preferences</summary>
      <div class="pool-minimum-grid">
        <label>Condition<select id="pool-condition"><option value="new">New</option><option value="refurbished">Refurbished</option><option value="any">Any condition</option></select></label>
        <label>Compatibility checks<select id="pool-compatibility-policy"><option value="exploratory">Explore more builds</option><option value="strict">Require complete specifications</option></select></label>
        <label>City / region<input id="pool-location" type="text" maxlength="160" placeholder="No location filter"></label>
        <label>Minimum RAM (GB)<input id="pool-ram" type="number" min="0" step="1" placeholder="16"></label>
        <label>Minimum VRAM (GB)<input id="pool-vram" type="number" min="0" step="1" placeholder="0"></label>
        <label>Minimum storage (GB)<input id="pool-storage" type="number" min="0" step="1" placeholder="500"></label>
      </div>
    </details>
    <div id="pool-plan" class="pool-plan" hidden></div>
    <button type="button" class="button primary" id="pool-start" hidden>Resume search</button>
    <div id="search-progress" class="search-progress" role="status" aria-live="polite" hidden></div>
    <section id="flow-progress" class="flow-progress" hidden aria-label="Recommendation progress" aria-live="polite">
      <div class="flow-progress-heading"><div class="flow-title"><span class="loading-spinner" aria-hidden="true"></span><strong id="flow-progress-title">Preparing search…</strong></div><span id="flow-progress-percent">0%</span></div>
      <div class="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" aria-label="Recommendation progress"><span id="flow-progress-bar"></span></div>
      <p id="flow-progress-message"></p>
    </section>
    <section id="live-activity" class="live-activity" aria-label="Live search activity" hidden>
      <div id="live-current"></div>
      <details class="activity-history" id="live-history" hidden>
        <summary>Recent activity</summary>
        <ol id="live-history-list"></ol>
      </details>
    </section>
    <div id="notice" class="notice" role="status" hidden></div>
    <details class="search-actions">
      <summary>More search options</summary>
      <div class="search-action-buttons">
        <button type="button" class="button" id="pool-recollect" hidden>Collect missing parts again</button>
        <button type="button" class="button" id="pool-optimize" hidden>Find builds</button>
      </div>
    </details>
    <details class="pipeline-details" id="search-details">
      <summary>Search details</summary>
      <ol class="pipeline-flow" aria-label="Recommendation pipeline">
        <li id="pipeline-plan" class="active"><span>1</span>Plan searches</li>
        <li id="pipeline-collect"><span>2</span>Collect parts</li>
        <li id="pipeline-verify"><span>3</span>Check data</li>
        <li id="pipeline-optimize"><span>4</span>Find builds</li>
        <li id="pipeline-recommend"><span>5</span>Results</li>
      </ol>
      <div id="pool-status" class="pool-status" hidden></div>
    </details>
    <p id="displayed-result-context" class="result-context" hidden></p>
    <div id="optimization-results" class="optimization-results" hidden></div>
  </section>

  <details class="panel manual-tool">
    <summary>Check a custom build (optional)</summary>
    <div class="manual-content">
    <div class="manual-intro"><div><strong>Already have parts?</strong><p>Search for CPU, GPU, RAM, and SSD, add them to the build, then choose <strong>Predict performance</strong>. You can also run the example without entering specifications.</p></div><button type="button" class="button" id="load-example">Run example</button></div>
    <section class="profile-bar panel">
      <label for="profile">Usage</label>
      <select id="profile" disabled><option>Loading profiles…</option></select>
      <p id="profile-description"></p>
      <span id="example-label" hidden>Example data only</span>
    </section>
  <div class="workspace">
    <section class="panel discover">
      <div class="section-heading"><h2>Find a part</h2></div>
      <form id="search-form" class="search-form">
        <label>Part<select id="search-component"><option>GPU</option><option>CPU</option><option>RAM</option><option>SSD</option><option>HDD</option></select></label>
        <label>Model<input id="search-query" type="search" placeholder="RTX 4060" maxlength="160" minlength="2" required></label>
        <label>Country<select id="search-country"><option value="ca">Canada</option><option value="us">United States</option><option value="jp">Japan</option></select></label>
        <button id="search-button" class="button primary" type="submit">Search</button>
      </form>
      <div class="search-toolbar"><p id="search-summary">Search stores or the local dataset.</p><button type="button" class="link-button" id="local-search">Search local dataset</button></div>
      <div id="search-results" class="product-grid" aria-live="polite"><div class="search-empty"><h3>No search yet</h3><p>Enter a component model above.</p></div></div>
    </section>

    <aside class="panel build-panel">
      <div class="section-heading"><h2>Selected parts</h2><button type="button" id="clear-build" class="link-button">Clear</button></div>
      <div id="build-parts" class="build-parts"></div>
      <div class="build-price"><span>Known prices</span><strong id="build-price">—</strong><small id="price-note">Add store listings to see prices.</small></div>
      <button type="button" id="evaluate" class="button primary evaluate-button" disabled>Predict performance</button>
    </aside>
  </div>

  <details id="advanced-details" class="panel advanced-panel">
    <summary>Optional technical details</summary>
    <div class="advanced-grid">
      <section class="specs-panel">
        <div class="section-heading"><h2>Technical specifications</h2></div>
        <div id="component-tabs" class="tabs" role="tablist" aria-label="Component specifications"></div>
        <div class="editor-top"><div><h3 id="editor-title">GPU specifications</h3><p id="editor-source">Select a part or enter its specifications.</p></div><button type="button" class="link-button" id="manual-part">Enter manually</button></div>
        <div id="feature-fields" class="feature-grid"></div>
        <details class="conditions"><summary>Benchmark settings</summary><p>Use the same settings when comparing builds.</p><div id="condition-fields" class="condition-grid"></div></details>
      </section>
      <section class="requirements-panel">
        <div class="section-heading"><h2>Requirements</h2></div>
        <p class="panel-intro">Capacity and compatibility checks are required for a total score.</p>
        <div class="capacity-table"><div class="capacity-head"><span>Capacity (GB)</span><span>Available</span><span>Needed</span></div><div id="capacity-fields"></div></div>
        <div id="compatibility-fields" class="compatibility-grid"></div>
        <p class="small-note">The model cannot verify BIOS, physical fit, power cables, or cooling.</p>
      </section>
    </div>
  </details>

  <section class="results-section" id="prediction-section" aria-live="polite" hidden>
    <div class="results-heading"><h2>Prediction result</h2><span id="result-release">Reference = 100</span></div>
    <div class="score-layout">
      <div class="total-card"><span>Total score</span><div id="total-score" class="total-score">—</div><p id="total-status">Add parts and run the prediction.</p><div id="score-weights" class="weight-list"></div></div>
      <div class="component-results" id="component-results"></div>
    </div>
    <div id="prediction-notes" class="prediction-notes" hidden></div>
    <details id="metric-details" class="panel metric-details"><summary>Detailed predictions</summary><div class="table-scroll"><table><thead><tr><th>Benchmark</th><th>Prediction</th><th>Unit</th><th>Index</th><th>Status</th></tr></thead><tbody id="metric-rows"><tr><td colspan="5">No prediction yet.</td></tr></tbody></table></div></details>
  </section>

  <details class="panel evidence-panel">
    <summary>Model validation results</summary>
    <div class="evidence-content"><p>Lower MAPE means lower average error.</p><div class="table-scroll"><table><thead><tr><th>Part</th><th>Benchmark</th><th>Validation MAPE</th><th>Test MAPE</th><th>Test models</th></tr></thead><tbody id="evidence-rows"><tr><td colspan="5">Loading…</td></tr></tbody></table></div></div>
  </details>
  <footer><span>Experimental prediction, not measured whole-PC speed.</span><a href="#" id="export-build">Export JSON</a></footer>
    </div>
  </details>
</main>
</body>
</html>
