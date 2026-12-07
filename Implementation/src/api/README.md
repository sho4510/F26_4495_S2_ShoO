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
  -> local_candidate_client.py (saved product names and prices; default)
     OR SearchAPI.io / Google Shopping (explicit optional provider)
  -> catalog/feature_catalog.py (match against local specification candidates)
  -> user selects a candidate in the browser
  -> POST /api/predict (performance prediction begins here)
```

The product names and prices returned by either candidate provider do not
determine performance. Prediction requires either a match from the local
specification catalog or physical specifications entered by the user.

## Whole-PC candidate-pool flow

The candidate-pool API searches for all parts needed by a complete desktop
build before an evolutionary algorithm evaluates combinations. Only the total
budget is required. If omitted, optional settings use these defaults:

- country: Canada (`ca`), which selects CAD;
- workload: `balanced_compute`;
- product condition: `new`;
- minimum capacities: 16 GB RAM, 0 GB VRAM, and 500 GB storage.

The current plan covers CPU, GPU, motherboard, RAM, SSD, PSU, case, and CPU
cooler. When `CANDIDATE_PROVIDER=scraperapi`, the plan uses one Google Shopping
search per component, capped by `SCRAPERAPI_SHOPPING_MAX_CALLS` (default 8 per
collection job) and a requested `max_cost` via `SCRAPERAPI_SHOPPING_MAX_CREDITS`
(default 25 per search). Confirm actual Shopping billing with the provider.
Live mode uses `CANDIDATE_LIVE_SEARCH=true` to bypass the short-lived listing
cache for each new collection. `CANDIDATE_INCLUDE_SAVED_OFFERS` defaults to
`false`, so old saved offers are not silently mixed into the online candidate
pool. The SQLite catalog can still supply compatibility facts; set
`CANDIDATE_INCLUDE_SAVED_OFFERS=true` only for an explicit hybrid pool.
Automatic paid page fallbacks share the supplementary request budget described below.
In ScraperAPI modes, automatic recollection and recommendation refresh do not
fall back to SearchAPI even if a SearchAPI key is present.
Only explicit currency is eligible for optimization; ambiguous dollar prices
are retained as unverified market estimates for review. Only structured product
identifiers are accepted;
Google Shopping references are not treated as direct merchant pages. City
targeting is not supported, even if a location is entered. Search results may
lack specifications, precise identity, current stock, and merchant links.
Alternatively, `CANDIDATE_PROVIDER=scraperapi_amazon` searches a single
Amazon market using `SCRAPERAPI_AMAZON_MAX_CALLS` and
`SCRAPERAPI_AMAZON_MAX_CREDITS` (defaults 8 and 25). Amazon ASINs are
retailer listing identifiers and are never treated as manufacturer GTINs or
MPNs. Stock and item condition remain unverified. Product detail lookups are
not integrated; URL, currency, and component specification still require review.
ScraperAPI candidate collection also consults the local saved inventory without
extra search calls. These offers retain their original source and observation
time; they may be stale, and a clean installation may lack enough candidates.
On recommendation refresh, a configured ScraperAPI key enables bounded product
discovery using a selected GTIN, brand/model, or product title as a query.
Targeted CPU/GPU repairs can use ScraperAPI Google SERP to find up to three
allowed manufacturer or country-specific retailer product pages. Search titles
and snippets are leads only. A new retailer product needs one independently
identified JSON-LD Product and an explicit-currency offer before it can supply
a new priced candidate. Ambiguous products and absent facts remain unresolved.
Amazon product search and details remain a fallback within the same budget.
Product details must independently expose a GTIN or brand plus exact model before
they become a separate candidate. Explicit prices in the requested currency are
attached to that product; an unrelated old Google offer is never relabelled.
When structured details omit a price, the system also tries the discovered direct
page within the page-fetch limit. Missing stock, condition, currency, and identity
remain unknown. A different RAM kit or board variant keeps its own specifications.
Recent verified prices take precedence over unverified duplicate offers of the
same exact SKU. Product cache version 2 retains titles, identifiers, specifications,
and available offer fields. `SCRAPERAPI_REFRESH_MAX_CALLS` defaults to 16 provider
attempts. In the automatic workflow these attempts share one supplement budget
with paid page-proxy fallbacks across collection and post-optimization repair;
cache hits make no new provider request. Manual refresh is a separate job with
its own bounded budget.

With SearchAPI, the initial plan performs one search and at most one detail
request per component, with a shared per-process `SEARCHAPI_MAX_CALLS` limit
(default 16) for new requests; cached results are free. SearchAPI mode disables
ScraperAPI page and refresh fallback even if a ScraperAPI key is configured.
Bare dollar prices are labelled unverified and excluded from EA budget checks.
In the default
local mode the initial searches read saved snapshots, so the initial commercial call count is
zero. If missing categories require automatic recollection and `SEARCHAPI_KEY`
is configured, up to two commercial requests per missing category are planned,
subject to the same per-process cap. For SearchAPI mode, the initial maximum is:

```text
8 component categories × 1 listing search = 8 calls
Up to 1 product-detail request × 8 categories = 8 calls
Default per-process maximum = 16 new SearchAPI calls
```

A valid local search-cache hit consumes no commercial provider request. The
job status reports
`provider_request_attempts`, `successful_new_calls`, `failed_provider_calls`,
and `cache_hits` separately. Failed or timed-out attempts can still consume
provider quota, so the provider account dashboard remains authoritative for
billing.

```text
POST /api/candidate-pools/plan
  -> review defaults, price bands, provider mode, and call maximum
POST /api/candidate-pools
  -> create a background collection job
GET /api/candidate-pools/{pool_id}
  -> poll progress, actual calls, candidate counts, and EA preflight readiness
POST /api/candidate-pools/{pool_id}/recollection
  -> search only categories with zero EA-eligible candidates and merge the results
POST /api/candidate-pools/{pool_id}/refresh
  -> check direct pages first and optionally use up to 16 commercial requests for missing information
POST /api/candidate-pools/{pool_id}/optimization
  -> run NSGA-II, inspect promising missing fields, repair within bounds, and optimize again
GET /api/candidate-pools/{pool_id}/optimization/status
  -> poll the background optimizer
GET /api/candidate-pools/{pool_id}/optimization
  -> read Pareto recommendations or missing-specification diagnostics
```

The optimizer can perform up to two automatic refinement rounds by default.
It selects missing fields from promising evaluated combinations and may target
blocked stronger CPU or GPU candidates whose missing inputs prevent evaluation.
Each repair creates a new candidate snapshot; the optimizer runs again against
the updated data. It stops on no useful changes, the two-round limit, cancellation,
or the round limit; paid requests also respect the shared call budget. Set `refine_missing` to `false` or
`max_refinement_rounds` to `0` in the optimization request to skip refinement.
The status response includes the current phase, round, calls, remaining budget,
and reason for stopping. A result may still contain conditional builds and
unresolved fields.

The first recommendation is the highest predicted performance among eligible
builds actually evaluated. Other displayed configurations include selected
Pareto choices and potentially cheaper or better-value alternatives. This is
not a guarantee of the global optimum; the budget is a ceiling, not a target.
Known incompatibilities remain excluded. Missing specifications stay unknown
until supported by source evidence, and a conditional build is not a verified
purchase recommendation.

In optional SearchAPI mode, detail calls are made only for deduplicated offers
that have a usable product page token and are still missing required
compatibility fields. They are capped at three per component category. Local
mode does not make product-detail API calls.

After collection, the API reports collected, excluded, and EA-eligible counts
for every category, plus the most frequent missing fields. The browser starts
one automatic targeted recollection when any category has zero eligible
candidates. It keeps the original candidates, changes the discovery queries,
and advances product-detail inspection to other offers. A second retry is
available from the UI, but retries are bounded to prevent an API-call loop.
NSGA-II remains disabled until every required category has at least one priced
candidate with the necessary compatibility evidence and workload prediction.

Completed snapshots are written under `data/candidate_pools/<pool_id>/` as
`plan.json`, `status.json`, and `pool.json`. These generated files are ignored
by Git. Known GPU, RAM, and SSD capacities below the requested minimums are
removed locally without additional API calls; unknown capacities remain marked
as unverified.

Structured label/value product specifications are normalized by
`catalog/specification_enrichment.py`. Each normalized field retains its source
URL, original label/value, retrieval time, and parser version. Missing values
remain `UNKNOWN`; the code never guesses a socket or connector from a title.

When an offer exposes a direct retailer or manufacturer page,
`catalog/specification_scraper.py` can fetch that page without consuming a
commercial search credit. It honors `robots.txt`, rejects private-network
destinations, caps redirects and response size, caches HTML for seven days, and
parses JSON-LD plus HTML specification tables. Scraped values are accepted only
after GTIN or brand-plus-MPN/model identity confirmation. At most two pages per
component category are attempted in one collection job.

Exact GTIN or brand-plus-MPN/model matches are persisted in the local SQLite
catalog at `data/catalog/component_specs.sqlite3`. A later collection reuses
that evidence without another product-detail request. Source priority prevents
a retailer or search result from overwriting a reviewed manufacturer value.
The read-only `/api/specifications` and `/api/specifications/stats` endpoints
show catalog contents and coverage; reviewed imports use
`python -m Implementation.src.catalog.specification_import`.

Candidate readiness means each category has an eligible part under the selected
`compatibility_policy`; it does not establish a mutually compatible whole build.
Collection defaults to `exploratory`, while `strict` remains available in the
optional frontend settings and API. Core sockets, memory types, cooler sockets,
PSU wattage and case formats remain required. Detailed missing dimensions,
connector counts and partial CPU support lists may become conditional checks.

The optimizer runs the shared validator for every chromosome and minimizes
price, negative workload performance, relative 90% interval width and unverified
check count. Known compatibility failures, budget overruns, missing required
performance predictions and unmet/unknown requested capacities remain excluded.
Exploratory `UNVERIFIED` builds keep their unknown evidence and a conditional
label; they are never counted as `COMPATIBLE`. Standalone
`POST /api/compatibility/validate` defaults to strict and accepts an explicit
`compatibility_policy` override.

Optimizer output is stored as `optimization_status.json` and
`optimization.json` beside the immutable candidate snapshot. If no feasible
build exists, the result reports common failed checks and missing fields.
Results separately report `eligible_builds_found`, `verified_builds_found` and
`conditional_builds_found`; `compatible_builds_found` counts only builds whose
modeled checks actually passed. The default is six distinct configurations total,
with CPU/GPU/platform variety preferred over cosmetic listing differences.

## Files

- `prediction_model_api.py`: FastAPI application, request validation,
  endpoints, and runtime calls.
- `local_candidate_client.py`: zero-credit search over saved candidate-pool
  snapshots; this is the default provider.
- `searchapi_client.py`: SearchAPI Google Shopping search, result normalization, and
  short-term caching; this is an optional provider.
- `../runtime/model_inference.py`: CatBoost input transformation, model loading,
  prediction, and inference orchestration.
- `../scorer/component_scoring.py`: Prediction normalization, workload-specific
  aggregation, and constraint checks.
- `../model/weights/`: Trained CatBoost and Transformer artifacts and encoder
  metadata.
- `../catalog/feature_catalog.py`: Matches product names against local
  specification candidates.
- `../catalog/specification_scraper.py`: Safely downloads and parses directly
  linked product specification pages.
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
| `POST` | `/api/candidate-pools/{pool_id}/recollection` | Add candidates for missing EA categories |
| `POST` | `/api/candidate-pools/{pool_id}/refresh` | Recheck direct pages, use bounded commercial fallback when configured, and report unresolved information |
| `POST` | `/api/candidate-pools/{pool_id}/cancel` | Cooperatively stop collection or optimization after the current operation |
| `GET` | `/api/catalog` | Search local specification data |
| `GET` | `/api/search` | Search products and prices through the configured provider |
| `POST` | `/api/candidate-pools/plan` | Preview defaults, searches, and maximum API calls |
| `POST` | `/api/candidate-pools` | Start background whole-PC candidate collection |
| `GET` | `/api/candidate-pools/{pool_id}` | Read collection progress and actual API usage |
| `POST` | `/api/candidate-pools/{pool_id}/optimization` | Start whole-PC NSGA-II optimization |
| `GET` | `/api/candidate-pools/{pool_id}/optimization/status` | Read optimizer progress and summary |
| `GET` | `/api/candidate-pools/{pool_id}/optimization` | Read Pareto recommendations or diagnostics |
| `POST` | `/api/compatibility/validate` | Validate one fully structured build |
| `POST` | `/api/predict` | Predict component performance and calculate a total score |

## Reliable collection and result display

Job-start endpoints accept an optional `Idempotency-Key` header (8–128 ASCII
letters, digits, dots, underscores, or hyphens). Repeating the same key and input
returns the original job without repeating paid work, including after a service
restart. Reusing a key for different input returns 409. The PHP proxy forwards
this header. A deliberate new search or retry uses a new key.

Collection status includes the original `request`, current `phase`, `updated_at`,
and `retryable` flag. Unexpected worker errors end as `FAILED`. Cancellation ends
as `CANCELLED`; the 15-minute cooperative deadline or service restart ends as
`INTERRUPTED`. Completed partial snapshots are retained. Startup recovery leaves
jobs owned by another live process alone. This local development service is
intended to run with one backend worker.

Cancel with `{"phase":"collection"}` or `{"phase":"optimization"}`. An in-flight
provider request may finish and incur its normal cost; checkpoints stop the next
operation. An optimizer cancellation or failure preserves its previous saved
result. Status reads never start a paid search.

The frontend retries failed status reads after 1.5, 3, 6, and 10 seconds, then
offers a free resume action. Displayed recommendations keep their original pool
and request criteria while a new job runs or fails. Each card refreshes its own
source pool. URLs preserve `pool` (displayed result), `job` (active job), and
`stage`; reloading restores the criteria and resumes status reads.
HTTP reads have a 10-second deadline; starts have a 30-second deadline covering
both fetch and JSON parsing. A timed-out start keeps its request key for replay.

In ScraperAPI modes, missing required specifications are supplemented after
catalog and direct-page checks. The default plan advertises at most 8 listing
requests and a separate shared supplement budget of at most 16 new requests.
The supplement covers stronger CPU/GPU searches, specification discovery and
detail calls, paid page-proxy requests, and up to two post-optimization repair
rounds. The plan also limits direct page reads to 16 and page-proxy requests to
10, both subject to the shared supplement budget when applicable. The requested
page-proxy `max_cost` is 10 credits per request, and other endpoint credits may
vary. Cache hits do not consume new provider requests. Authentication or quota
failures stop further paid fallback. Account billing is authoritative.

Saved inventory retains original price timestamps, verification provenance, and
specifications backed by saved evidence; newer SQLite values take precedence.
Duplicate listings are removed before the search limit, with at most two offers
per identified product so repeated aliases cannot hide other usable components.
This changes selection diversity without merging variant specifications. A
missing provider key still permits cached/inventory collection with zero
commercial requests; a clean installation with no usable data returns explicit
missing-component diagnostics.

A source warning, hidden cart-only price, or no feasible build is a reviewable
outcome. Only valid modeled combinations become candidates; unavailable data is
never replaced with invented prices or compatibility values.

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

From the repository root, create a virtual environment and install the runtime
dependencies once:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r Implementation/requirements.txt
python -m Implementation.src.catalog.specification_import \
  --input Implementation/data/catalog/manufacturer_verified_specs.json
python -m Implementation.src.catalog.specification_import \
  --input Implementation/data/catalog/manufacturer_research_20261130.json
```

Start FastAPI from the repository root:

```bash
python -m uvicorn Implementation.src.api.prediction_model_api:app --host 127.0.0.1 --port 8000
```

Candidate collection uses the custom local inventory provider by default. It
searches previously saved candidate snapshots and joins them to the local
SQLite specification catalog. The initial collection consumes zero commercial
API calls, and no key is required:

```dotenv
CANDIDATE_PROVIDER=local
```

This mode is reproducible and inexpensive, but it cannot discover a product
that has never been saved and its listing price may be stale. Recheck a
merchant page before purchasing.

The `research_offers_20261130.json` file includes manually researched offers;
their source capture times and availability are unknown. An allowed direct
product page can refresh a price only when a single structured offer has a
matching GTIN or brand plus MPN/model, an unambiguous price and currency, and
HTML fetched within the previous 15 minutes. Cached pages retain their original
observation time; blocked pages do not produce fresh prices. For the same
listing, the newest dated observation replaces older prices and stock states.
Explicitly out-of-stock or discontinued offers are excluded from EA. Each
collection attempts at most two direct pages per component category, prioritizing
direct links. Google search links are not direct retailer pages and do not
provide verified current prices. Unsupported or blocked sources remain unknown.

The compatibility result reports BIOS, PSU length and GPU power-cable clearance
as manual-review warnings when evidence is missing. The existing feasibility
checks remain useful for exploration, but a modeled-compatible result is not a
claim that the installed BIOS, physical clearances, cooling, or current offers
have all been verified. A negative BIOS confirmation for the selected CPU, or
a known PSU or GPU-cable clearance failure, excludes that build.

During price-band collection, candidates with manufacturer-verified or
manually verified records are prioritized before the result limit is applied.
The database joins them by explicit product identifiers; unknown or ambiguous
variants still need verification. If an offer contains a direct HTTPS product
URL, the specification scraper can also attempt that page without a product
detail API call. Search-engine listing URLs are not treated as product pages.

Set `SEARCHAPI_KEY` in the repository-root `.env` file and restart FastAPI to
allow automatic, bounded SearchAPI fallback for missing categories and for
the "Collect missing information again" button. A refresh attempts at most one
search and one product-detail request per component (maximum 16); cache hits
use no new request and authentication or quota failures stop subsequent calls.
`allow_commercial: false` in the refresh request disables that fallback.
Search results are attached to an existing candidate only when their explicit
identifiers match. Unconfirmed stock, BIOS and physical clearances remain
unconfirmed.

To use SearchAPI for the entire initial collection instead, also set:

```dotenv
CANDIDATE_PROVIDER=searchapi
SEARCHAPI_KEY=replace_with_your_actual_private_key
```

`SERPAPI_KEY` is no longer read by the application. The direct specification
scraper follows robots rules, validates product identity, and does not bypass
login pages, CAPTCHAs, or other access controls.

Start the PHP frontend in a separate terminal:

```bash
cd Implementation/src/frontend
PREDICTION_API_URL=http://127.0.0.1:8000 php -d allow_url_fopen=1 -S 0.0.0.0:8081 -t .
```

Open `http://localhost:8081/index.php` in a browser. The API can also be checked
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
