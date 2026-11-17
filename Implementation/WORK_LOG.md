# Implementation work log

This log records the major implementation changes completed between November 2
and November 16, 2026. Git remains the authoritative record of exact file-level
changes and commit times.

## November 2, 2026

- Added the deterministic whole-PC compatibility validator.
- Added explicit `COMPATIBLE`, `INCOMPATIBLE`, and `UNVERIFIED` outcomes.
- Added checks for CPU socket/support, RAM compatibility, PCIe and storage,
  physical case fit, PSU capacity/connectors, and CPU cooling.

Committed as `e496044`.

## November 4, 2026

- Documented the benchmark datasets, original sources, local paths, and units.
- Documented CatBoost versus Transformer held-out-hardware results.
- Added five-seed, hardware-disjoint Train/Calibration/Test experiments for 90%
  conformal prediction intervals.
- Added OpenBenchmarking RAMspeed research data and the STREAM external memory
  reference without mixing their native targets with deployed PassMark models.

Documentation commits: `8b88951`, `83b1328`, and `56aae61`.

## November 5, 2026

- Connected production uncertainty files to the ten deployed CatBoost targets.
- Added workload score normalization and weighted geometric aggregation.
- Added the local SQLite specification catalog, reviewed JSON import, evidence
  precedence, and exact identifier matching.
- Added SerpAPI product-detail enrichment and safer RAM/SSD title parsing.
- Added optional Open Icecat lookup by GTIN or exact brand plus MPN, response
  verification, caching, and API-use counters.
- Added reviewed manufacturer specification fixtures for the live integration.
- Extended compatibility handling for physical PCIe x16 slots and advisory
  cooler thermal ratings.
- Added NSGA-II whole-PC optimization for price, predicted performance, and
  uncertainty, with compatibility and capacity as hard constraints.
- Connected candidate collection, specification enrichment, prediction,
  validation, optimization, FastAPI, and the PHP frontend.
- Added automated tests for scoring, specifications, Icecat, compatibility,
  candidate enrichment, API behavior, and NSGA-II.

## November 6–16, 2026

- No additional source changes were found in the working workspace.
- Re-ran the complete test suite on November 16: 64 tests passed. One Starlette
  TestClient deprecation warning remains and does not fail the suite.

## End-to-end verification snapshot

The latest retained integration run successfully produced a compatible Pareto
recommendation from a cached candidate pool:

- price: CAD 1,648.83;
- normalized balanced-compute index: 156.33;
- experimental 90% interval: 117.64–207.76;
- conservative interval: 97.69–250.19; and
- compatibility status: `COMPATIBLE`.

The normalized index is a workload-specific recommendation value where 100 is
the configured reference. It is not a measured whole-PC benchmark score.

## Files intentionally excluded from Git

- `.env` and API credentials;
- generated SQLite, WAL, and shared-memory database files;
- SerpAPI and Open Icecat response caches;
- generated candidate-pool snapshots and local runtime files; and
- browser diagnostic output.

Open Icecat remains optional and is not configured by the committed
`.env.example`. A user must supply their own registered username or token in a
local `.env` file to enable live Icecat enrichment.
