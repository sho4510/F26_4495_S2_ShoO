# Project defense and demonstration guide

This guide is a map of the **current implementation** for a short final
presentation. Read it together with the submitted report; the report describes
the work at submission time, while the implementation may have changed since.
In particular, the submitted report describes SQLite and three optimization
objectives. The current Railway deployment uses PostgreSQL for the specification
catalog and the current optimizer uses four objectives, adding the number of
unknown compatibility checks. SQLite remains the default local option. Describe
the report as the historical snapshot and show the current code for these later
changes; PostgreSQL does not store the separate candidate pools or search cache.

## One-sentence explanation

The application collects candidate PC parts, combines available product
specifications with trained component-performance models, checks rule-based
compatibility, and uses NSGA-II to explore trade-offs between price, predicted
performance, uncertainty, and missing compatibility evidence.

It is a **decision-support prototype**. A predicted score is not a measured
whole-PC benchmark, and a conditional build is not a guarantee that every part
will work together or be available at the listed price.

## Suggested one-person presentation

The course instructions allow at most five minutes of slides and approximately
11–12 minutes for one presenter. Confirm the instructor's timekeeping and
reserve time for questions.

| Time | Action | Main point |
|---|---|---|
| 0:00–0:40 | Introduce the problem | Building a PC requires comparing price, performance, and compatibility together. |
| 0:40–1:30 | Show the framework | Follow user request → candidates → specifications → model → rules → NSGA-II → results. |
| 1:30–2:30 | Explain models and scoring | Separate CatBoost targets predict benchmark metrics; normalize against fixed references and apply workload weights. |
| 2:30–3:20 | Explain compatibility and EA | Reject known contradictions and show unknowns; search multiple objectives instead of looking at price alone. |
| 3:20–4:00 | Report evidence and limits | Cite held-out hardware results accurately; identify weak predictions and unverified specifications. |
| 4:00–8:30 | Demonstrate the app | Enter a budget and workload, show collection/progress, compare results, open compatibility and price details. |
| 8:30–11:30 | Questions, code, clean build | Open the relevant function immediately and show the clean-build procedure. |

Live search depends on the provider, credits, network, and available products.
Run one rehearsal first. Prepare screenshots or an existing result as a fallback,
and label it as a prior result rather than claiming it was fetched live. A
restart may remove candidate snapshots stored in the container filesystem.

## Request-to-result map

```text
Browser: budget, country, workload, minimum capacities
  -> PHP entry and proxy -> FastAPI validates the request
  -> provider searches for component listings
  -> candidate pool + product identity + specification catalog
  -> CatBoost benchmark predictions and experimental intervals
  -> compatibility rules and workload-specific score
  -> NSGA-II explores combinations under budget/capacity constraints
  -> Pareto choices, alternatives, evidence and warnings in browser
```

The catalog and a model feature table serve different purposes: the catalog
stores product compatibility facts and provenance; the model feature table
provides inputs used for performance prediction. A CPU benchmark score cannot
prove that a cooler fits the case.

## Where to open the code

Paths below are relative to the repository root. Search for the named function
in an editor if its line number has changed.

| Question | File and entry point | What it does |
|---|---|---|
| Where does the user enter a request? | `Implementation/src/frontend/index.php`; `app.js` → `candidatePoolPayload()` and `api()` | Renders the form, calls the PHP proxy, polls job status, and displays candidates. |
| How does PHP reach Python? | `Implementation/src/frontend/api.php` | Restricts allowed actions and forwards requests to the configured FastAPI service. |
| Where are API routes? | `Implementation/src/api/prediction_model_api.py` → `create_app()` | Defines request schemas and endpoints for planning, collection, refresh, optimization, status, prediction, and specifications. |
| Where are online offers collected? | `Implementation/src/api/scraperapi_shopping_client.py` → `ScraperAPIShoppingClient` | Collects bounded Google Shopping listings via ScraperAPI; listings are not automatically verified product-page prices. |
| How is a search turned into candidate parts? | `Implementation/src/candidates/candidate_pool.py` → `create_search_plan()`, `CandidatePoolBuilder.build()` / `_build()` | Plans component searches, normalizes listings, matches known facts, requests enrichment, predicts available performance, and saves a candidate snapshot. |
| Where is missing specification data handled? | `Implementation/src/catalog/specification_enrichment.py` → `extract_identifiers()` and `SpecificationEnricher.enrich()`; `specification_scraper.py` | Extracts identifiers and structured specifications from available source information. An exact product match matters. |
| Where are specifications kept? | `Implementation/src/catalog/specification_store.py`; `postgres_specification_store.py` → `lookup()` / `upsert()` | SQLite is used locally by default; Railway can use PostgreSQL. Records include fields and source evidence, and conflicting identities are not blindly merged. |
| Where is benchmark prediction performed? | `Implementation/src/runtime/model_inference.py` → `ComponentPredictor`, `predict_rows()` | Loads saved CatBoost models, encodes features, predicts native benchmark values, and reads matching reference/uncertainty artifacts. |
| Where are the weights? | `Implementation/src/model/weights/catboost_components/<task>/production/` | `catboost.cbm` contains trained model weights; `encoder.json`, `model_info.json`, `references.json`, and `uncertainty.json` support inference and interpretation. Transformer weights are in `transformer_components/` for comparison. |
| How is the overall index calculated? | `Implementation/src/scorer/component_scoring.py` → `relative_score()`, `aggregate()`, `score_build()` | Converts metrics to reference-relative scores, then applies selected workload weights using a weighted geometric mean. |
| How is compatibility checked? | `Implementation/src/compatibility/validator.py` → `validate_build()`, `COMPATIBILITY_RULES` | Applies explicit rules for socket, memory, PCIe/storage, physical fit, power and cooling. Individual clauses can pass, fail, or be unknown. |
| How does EA work? | `Implementation/src/optimizer/nsga2_optimizer.py` → `WholePCProblem.evaluate_vector()`, `optimize_pool()` | Maps eight integers to parts, evaluates constraints and four objectives, and explores non-dominated solutions using `pymoo` NSGA-II. |
| Is missing data retried? | `Implementation/src/api/recommendation_workflow.py` → `RecommendationWorkflow.run()` | Can target missing information and re-optimize in bounded rounds; success depends on the available sources and identifiers. |
| How were models prepared? | `Implementation/src/process/catboost_datasets.py`; `Implementation/src/train/catboost_train.py` | Builds target datasets and trains/evaluates CatBoost. `catboost_conformal.py` and `calibrate_production_uncertainty.py` document interval experiments and deployed artifact calibration. |

Useful commands from the repository root:

```bash
git status --short
rg -n 'def validate_build|COMPATIBILITY_RULES' Implementation/src/compatibility/validator.py
rg -n 'def evaluate_vector|def optimize_pool|objectives =' Implementation/src/optimizer/nsga2_optimizer.py
rg -n 'PROFILES =|def relative_score|def aggregate' Implementation/src/scorer/component_scoring.py
rg -n 'class ComponentPredictor|def predict_rows' Implementation/src/runtime/model_inference.py
```

## Explain the important decisions

### Prediction and accuracy

Ten CatBoost models predict distinct benchmark targets: Blender CPU/GPU,
Cinebench R23 CPU single/multi, Geekbench GPU compute, RAM latency/read/write,
and SSD/HDD Disk Mark. Transformer weights remain as research comparison
artifacts. The deployed runtime uses CatBoost; do not claim it beats the
Transformer on every target.

Hardware-group holdouts reduce leakage from repeated rows of the same hardware.
The three-seed model-comparison results and the deployed single-model results
are different experiments. The deployed release reports **9.52% MAPE** for
Cinebench R23 multi, **20.36%** for Geekbench GPU compute, **60.85%** for
Blender GPU, and **46.83%** for SSD Disk Mark. MAPE is average absolute
percentage error over that test set; it is not a per-device guarantee. Sources:
`Implementation/results/production_catboost_performance.csv` and
`Implementation/src/model/README.md`.

The saved 90% ranges are **experimental retrospective split-conformal
diagnostics**, calibrated and audited using held-out hardware groups. They do
not promise 90% coverage for every unseen GPU, architecture, or market shift.
The generated recommendation-index range is an aggregation of component ranges;
it has not been established as a calibrated 90% interval for a whole PC.

### Index and weights

Each positive metric is compared with a fixed reference under the same
benchmark context. For higher-is-better metrics:

```text
metric index = 100 × predicted benchmark / reference benchmark
```

Latency uses the inverse ratio. For `balanced_compute`, the selected weights
are 15% CPU single, 35% CPU multi, and 50% GPU compute. These are design
preferences, not weights learned from measured application traces; RAM and SSD
performance are not part of that profile's total. The weighted geometric mean
combines these ratios, producing a **workload-specific recommendation index**.
It does not turn the score into a measured or universal PC-speed percentage.

### Compatibility and search

Example rule: CPU socket `AM5` and motherboard socket `LGA1700` are a known
contradiction, so the combination fails. When the BIOS version or case
clearance is missing, the relevant check is unknown. In the default
`exploratory` policy, some builds with unknown details can be shown as
conditional; the optional `strict` policy requires complete modeled evidence.
Both reject known contradictions. A title hint or a count of passed checks is
not proof of a safe purchase.

An EA chromosome chooses one entry for each of eight categories: CPU, GPU,
motherboard, RAM, SSD, PSU, case, and cooler. `WholePCProblem` evaluates budget,
capacity, compatibility, and required prediction constraints. NSGA-II then
minimizes price, negative predicted index, relative interval width, and the
number of unknown checks. The result is a set of trade-offs **among the builds
actually explored**, not a proof of the global optimum. The optimizer searches
the candidate snapshot; it does not retrain CatBoost or continually discover
every product on the web.

## Live demonstration checklist

1. Open the deployed app and confirm the PIN and provider are configured; do
   not display keys, passwords, database URLs, or environment-variable values.
2. Enter a budget and workload, then start the single search flow. Explain the
   current phase while it runs. Provider searches and refreshes may use paid
   credits; check the displayed limit and provider dashboard before the demo.
3. Compare at least two options if they are available. Explain that the budget
   is a maximum, so an option need not spend the whole amount.
4. Expand one build. Show the parts, total price, performance index, price
   source and compatibility details. Point to unknown checks and distinguish a
   search-listing price from one checked on a product page.
5. Open the corresponding code from the table above. Explain one concrete
   socket or SSD rule and one objective in `evaluate_vector()`.
6. If the search is blocked or empty, show the provider error and a clearly
   labeled previously captured result. Explain that no new result was fetched.

## Clean build on a separate checkout

Use a fresh clone rather than deleting or resetting the working project. Docker
must already be installed and running. The Docker build needs network access to
install dependencies; model weights and retained input data are in the repo.

```bash
git clone https://github.com/sho4510/F26_4495_S2_ShoO.git pc-build-defense-clean
cd pc-build-defense-clean
docker build -t pc-build-defense .
```

For a local smoke test, enter a temporary PIN when prompted and keep it private:

```bash
read -rs -p 'Temporary local PIN: ' APP_PIN; echo
export APP_PIN
docker run --rm -p 8081:8080 -e APP_PIN -e CANDIDATE_PROVIDER=local pc-build-defense
```

Open <http://localhost:8081/>. The local provider has no guaranteed saved
offers in a fresh container, so a healthy clean build does not by itself prove
that live candidate collection will succeed. `Ctrl+C` stops the container.
For a live search, configure the provider and its key securely in the environment;
network access and sufficient provider credits are required. Never commit keys
or a database connection string. The Railway service also needs its own
environment variables; the laptop's `.env` does not automatically update them.

For a non-Docker setup, see [`README.md`](README.md) and
[`LAPTOP_SETUP.md`](LAPTOP_SETUP.md). A separate pytest installation is needed
for tests because `pytest` is not in the runtime requirements.

**Verification on December 10, 2026:** A clean archive of application commit
`ab17512` built successfully with Docker. A temporary container started the
PHP frontend and FastAPI backend; the authenticated health endpoint returned
`status: ok` and `model_ready: true` with 16 local specification records. This
was a startup check, not a live online-search or recommendation test. The test
suite separately reported 90 passed and 10 skipped in the development
environment; skipped tests were not verified by that run.

## Questions to practice

- **What is novel?** The project combines several benchmark-specific predictors,
  specification evidence, explicit compatibility rules, uncertainty and
  multi-objective search in one PC-build workflow. This is an engineering
  integration; it is not a claim of a new ML algorithm.
- **Why CatBoost?** It was a practical tabular-data baseline and performed
  better on most selected tasks in the recorded comparison. Transformer was
  better on some targets, so a future hybrid needs a fresh validation protocol.
- **Why different models?** Blender rendering, CPU processing, RAM access and
  storage performance are different targets with different units and contexts.
- **Why not add raw scores?** Their scales differ. Relative normalization and
  declared weights make the aggregation interpretable, but still subjective.
- **Why is the budget not fully spent?** It is a ceiling; a cheaper configuration
  can remain non-dominated, especially with limited candidate coverage.
- **Why are some checks unknown?** Exact product identifiers, BIOS revision,
  connector counts, dimensions, temperatures, or seller information can be
  absent. A lookup or retry cannot safely invent them.
- **Does the EA learn?** It evolves combinations using the fixed models and
  rules. It does not learn a new performance model during each recommendation.
- **What remains?** Broader verified specifications, fresher identity-matched
  seller prices and stock, stronger held-out-hardware accuracy, prospective
  uncertainty validation, and application-level evaluation against real builds.
