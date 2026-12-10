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

</main>
</body>
</html>
