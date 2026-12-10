# BuildWise architecture

This guide maps the current code to each part of the application. Paths in the
table are relative to the `Implementation/` directory unless otherwise noted.
See [RUN_GUIDE.md](RUN_GUIDE.md) for startup
commands and [MINIMUM_IMPLEMENTATION.md](MINIMUM_IMPLEMENTATION.md) for the
essential implementation concepts.

## Recommendation flow

```mermaid
flowchart TD
    User[User: budget, country, workload] --> Frontend[Frontend: PHP / JavaScript]
    Frontend --> API[API: FastAPI and workflow]
    API --> Pool[Candidates: collect and prepare parts]
    Pool --> Sources[Online provider or saved offers]
    Sources --> Pool
    Pool --> Catalog[Catalog: match and enrich specifications]
    Catalog <--> DB[(SQLite locally / PostgreSQL on Railway)]
    Pool --> Runtime[Runtime: CatBoost predictions]
    Weights[Model: saved weights and metadata] --> Runtime
    Catalog --> Pool
    Runtime --> Pool
    Pool --> EA[Optimizer: NSGA-II]
    EA --> Rules[Compatibility: rule-based checks]
    EA --> Scorer[Scorer: workload performance index]
    Rules --> EA
    Scorer --> EA
    EA --> API
    API --> Frontend
    Frontend --> Results[Candidate builds, prices and warnings]
```

1. The user enters a budget and workload in the browser. PHP forwards requests
   to the Python API; JavaScript polls the status and renders the result.
2. The API plans a search and starts a collection job. The selected provider
   searches online or reads saved inventory. External searches may require a
   key, consume credits, fail, or return incomplete information.
3. The candidate builder normalizes offers, matches available specifications,
   and prepares component-level predictions. The catalog stores specification
   evidence and can retrieve additional data where sources permit.
4. The optimizer combines CPU, GPU, motherboard, RAM, SSD, PSU, case, and cooler
   candidates. For each build it invokes compatibility rules and calculates a
   workload-specific index. NSGA-II explores price, performance, uncertainty,
   and the number of unknown compatibility checks.
5. The API returns selected trade-offs and warnings. The workflow can perform
   bounded follow-up checks for missing facts and then optimize again.

This diagram describes responsibilities, not a guarantee that every stage has
complete data. In exploratory mode a candidate with missing compatibility
evidence can be shown for review; a known rule failure is not accepted.

## Folder and file responsibilities

| Folder | Role | Important files |
| --- | --- | --- |
| [`src/frontend/`](src/frontend/) | Browser interface, PIN gate, PHP-to-API proxy, and result display. | `index.php`, `app.js`, `api.php`, `pin_gate.php`, `styles.css` |
| [`src/api/`](src/api/) | HTTP endpoints, provider clients, job state, and orchestration. | `prediction_model_api.py`, `recommendation_workflow.py`, `scraperapi_shopping_client.py`, `job_registry.py` |
| [`src/candidates/`](src/candidates/) | Search plan, offers, candidate pool, enrichment, and job controls. | `candidate_pool.py`, `job_control.py` |
| [`src/catalog/`](src/catalog/) | Product identity, specification extraction, evidence, storage, and lookup. | `specification_enrichment.py`, `specification_scraper.py`, `specification_store.py`, `postgres_specification_store.py`, `feature_catalog.py` |
| [`src/runtime/`](src/runtime/) | Load trained CatBoost artifacts, prepare inputs, and predict benchmark values. | `model_inference.py`, `catboost_cli.py` |
| [`src/model/`](src/model/) | Model architecture and saved weights, encoders, references, and metadata. | `transformer_model.py`, `weights/catboost_components/`, `weights/transformer_components/` |
| [`src/scorer/`](src/scorer/) | Normalize benchmark estimates and combine them using a workload profile. | `component_scoring.py` |
| [`src/compatibility/`](src/compatibility/) | Apply deterministic socket, memory, power, fit, storage, and cooling rules. | `validator.py` |
| [`src/optimizer/`](src/optimizer/) | Evaluate PC combinations and search for trade-offs with NSGA-II. | `nsga2_optimizer.py` |
| [`src/process/`](src/process/) | Prepare raw benchmark and specification data for model experiments. | `catboost_datasets.py`, `blender_transformer_data.py` |
| [`src/train/`](src/train/) | Train and evaluate models; create reports and uncertainty artifacts. | `catboost_train.py`, `transformer_catboost_comparison.py`, `catboost_conformal.py` |
| [`data/`](data/) | Raw and processed benchmark data and reviewed catalog sources. | `raw/`, `processed/`, `catalog/` |
| [`results/`](results/) | Saved performance tables, plots, and research results. | `production_catboost_performance.csv`, `model_performance.csv` |
| [`tests/`](tests/) | Automated checks for compatibility rules, evidence, and catalog storage. | `test_bios_compatibility_regression.py`, `test_storage_interface_regression.py`, `test_catalog_migration.py` |
| [`../ReportsAndDocuments/`](../ReportsAndDocuments/) | Submitted report, presentation deck, and speaker notes. | `ShoO_FinalReport.pdf`, `BuildWise_Final_Presentation.pptx` |

## Training and application: separate paths

```text
Offline research and training:
data/raw/ -> src/process/ -> prepared datasets -> src/train/
          -> src/model/weights/ + results/

Application recommendation:
src/frontend/ -> src/api/ -> src/candidates/ + src/catalog/
              -> src/runtime/ + saved CatBoost weights
              -> src/optimizer/ + src/compatibility/ + src/scorer/
              -> src/frontend/
```

The production runtime uses CatBoost. The retained Transformer code and weights
support research comparisons; the optimizer does not retrain either model when
a user starts a search. The workload index combines normalized component
estimates and is not a measured universal whole-PC benchmark.

The specification catalog uses SQLite by default locally and PostgreSQL in
the current Railway deployment. Candidate-pool snapshots and caches are stored
separately and are not automatically made durable by the PostgreSQL catalog.
Prices, stock, exact product identity, BIOS and physical clearance can remain
unconfirmed even when a recommendation is displayed.
