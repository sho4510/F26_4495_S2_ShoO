# Prediction API

This directory contains the FastAPI layer that connects the frontend to the
local performance-prediction system.

`prediction_model_api.py` does not send an HTTP request to a separate model
API. It calls `ComponentPredictor` from `runtime/model_inference.py` directly
inside the same Python process. The HTTP API is the entry point, the runtime
performs inference, and `model/weights` contains the trained model artifacts.

## Complete prediction flow

```mermaid
flowchart TD
    A[Browser: frontend/app.js] -->|JSON| B[frontend/api.php]
    B -->|POST /api/predict| C[api/prediction_model_api.py]
    C --> D[Pydantic: validate input types and ranges]
    D --> E[runtime/model_inference.py<br/>ComponentPredictor.evaluate]
    E --> F[encoder.json<br/>encode and normalize inputs]
    E --> G[references.json<br/>reference values for matching benchmark conditions]
    E --> H[catboost.cbm<br/>predict component performance]
    F --> H
    G --> H
    H --> I[scorer/component_scoring.py<br/>normalize and aggregate scores]
    I --> J[Predictions, component scores, total score, and warnings]
    J -->|JSON response| B
    B --> A
```

The code executes the following steps:

1. `frontend/app.js` converts the selected components, specifications,
   workload profile, capacity requirements, and compatibility checks into JSON.
2. `frontend/api.php?action=predict` forwards that JSON to the local FastAPI
   endpoint at `POST /api/predict`. PHP does not run the model.
3. `PredictionRequest` validates field names, value types, and allowed ranges.
4. `ComponentPredictor.evaluate()` selects the CatBoost models for the provided
   CPU, GPU, RAM, SSD, and HDD inputs.
5. `predict_rows()` prepares the inputs with `encoder.json` and
   `references.json`, predicts benchmark values with `catboost.cbm`, and loads
   the model-matched experimental interval from `uncertainty.json`.
6. `score_build()` converts each prediction into a relative score where the
   fixed reference is `100`, then calculates a weighted geometric mean for the
   selected workload profile.
7. The API returns individual predictions, 90% plausible ranges, component
   scores, the total score, validation evidence, and warnings as JSON. PHP
   forwards the response to the browser.

The runtime caches repeated predictions for identical inputs. The API currently
uses the CatBoost artifacts in
`model/weights/catboost_components`. The `transformer.pt` files are
research comparison models and are not used by this production API flow.

## Separate product-search flow

Product search and performance prediction are separate operations.

```text
Browser
  -> frontend/api.php?action=search
  -> GET /api/search
  -> SerpAPI / Google Shopping (product names and prices)
  -> catalog/feature_catalog.py (match against local specification candidates)
  -> user selects a candidate in the browser
  -> POST /api/predict (performance prediction begins here)
```

The product names and prices returned by `serp_api.py` do not determine
performance. Prediction requires either a match from the local specification
catalog or physical specifications entered by the user.

## Whole-PC candidate-pool flow

The candidate-pool API searches for all parts needed by a complete desktop
build before an evolutionary algorithm evaluates combinations. Only the total
budget is required. If omitted, optional settings use these defaults:

- country: Canada (`ca`), which selects CAD;
- workload: `balanced_compute`;
- product condition: `new`;
- minimum capacities: 16 GB RAM, 0 GB VRAM, and 500 GB storage.

The current plan covers CPU, GPU, motherboard, RAM, SSD, PSU, case, and CPU
cooler. Each component is searched in two broad price bands. Therefore, one
fresh collection has this fixed upper bound:

```text
8 component categories × 2 price bands = 16 listing-search calls
Up to 1 broader fallback × 8 categories = 8 fallback calls
Up to 3 structured product-detail requests × 8 categories = 24 detail calls
Maximum = 48 SerpAPI calls
Optional: up to 3 Open Icecat lookups × 8 categories = 24 exact-ID lookups
```

A valid local search-cache hit consumes no new application request, so a
repeated identical collection can use zero new calls. The job status reports
`provider_request_attempts`, `successful_new_calls`, `failed_provider_calls`,
and `cache_hits` separately. Failed or timed-out attempts can still consume
provider quota, so the provider account dashboard remains authoritative for
billing.

Open Icecat calls use a separate cache and counter. They run only when Open
Icecat is configured, required fields are still missing, and a candidate has a
GTIN or an exact brand-plus-MPN identity. Provider product IDs and titles are
not sent as substitutes for an MPN.

```text
POST /api/candidate-pools/plan
  -> review defaults, price bands, and the 48-call worst-case maximum
POST /api/candidate-pools
  -> create a background collection job
GET /api/candidate-pools/{pool_id}
  -> poll progress, actual calls, cache hits, and candidate counts
POST /api/candidate-pools/{pool_id}/optimization
  -> generate combinations, validate each evaluation, and run NSGA-II
GET /api/candidate-pools/{pool_id}/optimization/status
  -> poll the background optimizer
GET /api/candidate-pools/{pool_id}/optimization
  -> read Pareto recommendations or missing-specification diagnostics
```

Detail calls are made only for deduplicated offers that have a usable product
page token and are still missing required compatibility fields. They are capped
at three per component category. Listing and detail responses have independent
local caches, so the actual count can be much lower than the maximum.

Completed snapshots are written under `data/candidate_pools/<pool_id>/` as
`plan.json`, `status.json`, and `pool.json`. These generated files are ignored
by Git. Known GPU, RAM, and SSD capacities below the requested minimums are
removed locally without additional API calls; unknown capacities remain marked
as unverified.

Structured label/value product specifications are normalized by
`catalog/specification_enrichment.py`. Each normalized field retains its source
URL, original label/value, retrieval time, and parser version. Missing values
remain `UNKNOWN`; the code never guesses a socket or connector from a title.

Exact GTIN or brand-plus-MPN/model matches are persisted in the local SQLite
catalog at `data/catalog/component_specs.sqlite3`. A later collection reuses
that evidence without another product-detail request. Source priority prevents
a retailer or search result from overwriting a reviewed manufacturer value.
The read-only `/api/specifications` and `/api/specifications/stats` endpoints
show catalog contents and coverage; reviewed imports use
`python -m Implementation.src.catalog.specification_import`.

For automatic Open Icecat enrichment, register an Open Icecat channel-partner
account and add one of these settings to the project `.env`:

```text
ICECAT_USERNAME=your_open_icecat_username
# Or use the token issued in MyIcecat:
# ICECAT_API_TOKEN=your_api_token
# ICECAT_CONTENT_TOKEN=your_optional_content_token
```

The API reports `open_icecat_requests`, `open_icecat_calls`,
`open_icecat_cache_hits`, `open_icecat_matches`, `open_icecat_not_found`, and
`open_icecat_failures` for every collection job.

Candidate collection itself reports `ready_for_ea: false` because raw shopping
offers have not yet passed combination-level checks. The optimization endpoint
encodes one candidate index for each of the eight components, calls the shared
compatibility validator for every evaluated chromosome, and runs NSGA-II with
three objectives: minimize cached total price, maximize the workload score, and
minimize relative 90% interval width. Budget, capacity, compatibility, and
required performance data are hard constraints. `UNKNOWN` compatibility is
infeasible.

Optimizer output is stored as `optimization_status.json` and
`optimization.json` beside the immutable candidate snapshot. If no feasible
build exists, the result reports common failed checks and missing fields rather
than returning an unverified recommendation.

## Files

- `prediction_model_api.py`: FastAPI application, request validation,
  endpoints, and runtime calls.
- `serp_api.py`: SerpAPI Google Shopping search, result normalization, and
  short-term caching.
- `../runtime/model_inference.py`: CatBoost input transformation, model loading,
  prediction, and inference orchestration.
- `../scorer/component_scoring.py`: Prediction normalization, workload-specific
  aggregation, and constraint checks.
- `../model/weights/`: Trained CatBoost and Transformer artifacts and encoder
  metadata.
- `../catalog/feature_catalog.py`: Matches product names against local
  specification candidates.
- `../catalog/icecat_client.py`: Exact GTIN/brand-plus-MPN Open Icecat JSON
  lookup, identity verification, normalization, and long-term caching.
- `../candidates/candidate_pool.py`: Creates the fixed search plan, collects
  offers in the background, records API usage, and stores versioned snapshots.
- `../optimizer/nsga2_optimizer.py`: Generates categorical whole-PC
  combinations, verifies constraints, runs NSGA-II, and stores Pareto results.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Report model and search-service status |
| `GET` | `/api/model` | Return input fields, workload profiles, and validation accuracy |
| `GET` | `/api/example` | Return demonstration input data |
| `GET` | `/api/catalog` | Search local specification data |
| `GET` | `/api/search` | Search products and prices through SerpAPI |
| `POST` | `/api/candidate-pools/plan` | Preview defaults, searches, and maximum API calls |
| `POST` | `/api/candidate-pools` | Start background whole-PC candidate collection |
| `GET` | `/api/candidate-pools/{pool_id}` | Read collection progress and actual API usage |
| `POST` | `/api/candidate-pools/{pool_id}/optimization` | Start whole-PC NSGA-II optimization |
| `GET` | `/api/candidate-pools/{pool_id}/optimization/status` | Read optimizer progress and summary |
| `GET` | `/api/candidate-pools/{pool_id}/optimization` | Read Pareto recommendations or diagnostics |
| `POST` | `/api/compatibility/validate` | Validate one fully structured build |
| `POST` | `/api/predict` | Predict component performance and calculate a total score |

## Minimal `/api/predict` request

```json
{
  "profile": "cpu_compute",
  "features": {
    "CPU": {
      "cores": 8,
      "threads": 16,
      "base_mhz": 3800,
      "boost_mhz": 4700,
      "cache_l3_kb": 32768,
      "tdp_w": 105,
      "vendor": "amd",
      "segment": "Desktop"
    }
  },
  "available": {"ram_gb": 32, "vram_gb": 0, "storage_gb": 1000},
  "required": {"ram_gb": 16, "vram_gb": 0, "storage_gb": 500},
  "compatibility": {
    "socket": true,
    "memory": true,
    "pcie": true,
    "case_fit": true,
    "psu": true,
    "cooling": true
  }
}
```

The API can return individual CPU predictions from this request. However, the
total score is `null` when required performance metrics or constraint data are
missing. Check `status`, `missing_weighted_metrics`, and
`unverified_constraints` in the response to identify the missing information.

## Start the services

Start FastAPI from the repository root:

```bash
python -m uvicorn Implementation.src.api.prediction_model_api:app --host 127.0.0.1 --port 8000
```

Start the PHP frontend in a separate terminal:

```bash
php -S 127.0.0.1:8080 -t Implementation/src/frontend
```

Open `http://127.0.0.1:8080/` in a browser. The API can also be checked
directly:

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/model
```

For safety, `api.php` connects only to a local API host. Set
`PREDICTION_API_URL` to change the local port or address. External hosts are not
allowed.

## Response fields

- `component_predictions`: Raw benchmark values predicted by the models.
- `metric_scores`: Each prediction converted into a relative index where the
  reference is `100`.
- `component_scores`: Aggregated CPU, GPU, RAM, SSD, and HDD scores.
- `total_performance_score`: Recommendation score for the selected workload
  profile.
- `equal_weight_sensitivity_score`: Diagnostic score using the same required
  metrics with equal weights; it does not replace the workload-specific score.
- `total_performance_interval_90`: Experimental plausible range propagated from
  the model intervals through the same score calculation.
- `conservative_total_performance_interval_90`: Wider range calibrated so that
  all retained contexts for one hardware group are treated together.
- `quality_evidence`: Model validation results.
- `warnings`: Notices about out-of-training-range inputs and experimental
  evaluations.
- `status`: Indicates whether a total score is available or whether constraints
  or required inputs are missing.

`total_performance_score` is not a measured whole-PC benchmark. It is an
experimental recommendation score for comparing builds with the same workload
profile and reference set.

The interval is a retrospective split-conformal diagnostic, not a guarantee for
a new architecture or a changed market distribution. Its `audit_coverage` and
calibration scope are returned with each component prediction.
