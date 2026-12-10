# BuildWise: minimum implementation and technical guide

This is an instructional blueprint for the existing project, not a replacement
implementation. The purpose is to explain the smallest useful recommendation
flow and the files that implement it. The application contains additional
provider, retry, reporting, training, and deployment features.

## What the application does

A user supplies a budget and workload. The system collects candidate parts,
looks up their specifications, estimates benchmark performance, evaluates
compatibility, and explores combinations. The result is a set of candidate
builds with estimated prices, a workload-specific index, and any warnings.

```text
User request -> candidate collection -> specification lookup/enrichment
             -> component benchmark predictions -> candidate pool
             -> NSGA-II: validate + score each build -> results in browser
```

The real workflow can revisit missing specifications and optimize again; it is
not a single guaranteed successful network request. In particular, product
listings can be incomplete, prices can change, and provider requests can fail.

## Minimum concepts to understand

| Concept | Meaning in this project |
| --- | --- |
| Candidate | One part and an associated offer, such as an identified CPU with a price. Offers and exact hardware identities are separate facts. |
| Specification | Evidence such as socket, RAM type, dimensions, or connector count. A title alone may not identify the exact product variant. |
| Benchmark prediction | A CatBoost model estimates a specific benchmark from component features; it is not a measured result for the assembled PC. |
| Compatibility rule | A deterministic check returns `PASS`, `FAIL`, or `UNKNOWN`. Known contradictions cannot be justified by a high performance score. |
| Normalized index | A benchmark estimate is divided by a same-context reference and combined using a workload profile; the result is not universal whole-PC performance. |
| NSGA-II | An evolutionary search evaluates different builds and retains trade-offs; it does not train the CatBoost models or prove a global optimum. |

## Essential folders and files

Paths below start at `Implementation/`.

| Role | Location | Minimum responsibility |
| --- | --- | --- |
| User interface | `src/frontend/index.php`, `app.js`, `api.php` | Collect inputs, display progress and recommendations, proxy supported API requests. |
| API and workflow | `src/api/prediction_model_api.py`, `recommendation_workflow.py` | Validate inputs, start background collection and optimization, return job status and results. |
| Offer collection | `src/api/scraperapi_shopping_client.py`, `src/api/local_candidate_client.py` | Provide online listings or previously saved local inventory. Online collection needs separate provider configuration. |
| Candidate pool | `src/candidates/candidate_pool.py` | Normalize offers, prepare component features and predictions, and persist the candidate snapshot. |
| Specification catalog | `src/catalog/specification_enrichment.py`, `specification_store.py`, `postgres_specification_store.py` | Match sufficiently identified products, record source evidence, and load compatible facts. |
| Model inference | `src/runtime/model_inference.py` and `src/model/weights/catboost_components/` | Load saved CatBoost models, encoders and metadata to estimate benchmark values. |
| Compatibility | `src/compatibility/validator.py` | Apply explicit socket, memory, storage, fit, power and cooling rules. |
| Scoring | `src/scorer/component_scoring.py` | Normalize metrics against references and aggregate the selected workload's required metrics. |
| Search | `src/optimizer/nsga2_optimizer.py` | Encode a build as part choices; evaluate constraints and four optimization objectives. |
| Data and results | `data/`, `results/` | Store benchmark sources, prepared features, reviewed catalog inputs and evaluation results. |

SQLite is the default local specification store; the hosted deployment can use
PostgreSQL. Candidate snapshots and caches are separate files; PostgreSQL does
not automatically make those files durable.

## Implement the minimum flow

1. **Define input and candidate schemas.** Accept a positive budget, country,
   workload, and optional minimum RAM, VRAM and storage. Represent each offer
   with its part category, price, currency, product identity, and source. Keep
   absent fields unknown instead of substituting invented values.
2. **Build the candidate pool.** Collect at least one suitable option per
   category: CPU, GPU, motherboard, RAM, SSD, PSU, case and cooler. For a
   network-free prototype, explicitly supplied synthetic fixtures can replace
   an online provider. A fresh local database may not contain enough offers.
3. **Enrich specifications.** Match available catalog records using identifiers
   supported by the evidence. Save the value and its source; avoid copying
   variant-specific dimensions onto a generic GPU listing.
4. **Predict each available benchmark.** Convert the component's feature values
   using the saved encoder and load the matching CatBoost model and reference.
   The current release uses separate targets, such as CPU Cinebench R23 multi
   and GPU Blender; do not add their raw scores together.
5. **Evaluate each build.** Apply compatibility rules and user requirements,
   then compute a workload score from the necessary component predictions.
   Under exploratory policy, unknown checks may be shown with warnings; known
   failures remain constraints. Strict policy also constrains missing facts.
6. **Search and display.** Use NSGA-II to compare feasible combinations and
   present available trade-offs, prices, evidence and remaining unknowns. The
   actual search is bounded and may return no candidate.

This conceptual pseudocode shows the responsibilities; it is not a drop-in API:

```python
request = parse_and_validate_user_input()
offers = collect_online_or_use_saved_offers(request)
pool = []
for offer in offers:
    candidate = normalize_offer(offer)
    candidate = enrich_from_catalog_and_sources(candidate)
    candidate.predictions = predict_available_benchmarks(candidate.features)
    pool.append(candidate)

def evaluate_build(parts):
    compatibility = validate_rules(parts)
    score = workload_index(parts.predictions, request.workload)
    constraints = budget_capacity_prediction_and_compatibility(parts, score)
    objectives = [price(parts), -score, relative_uncertainty(parts),
                  count_unknown_checks(compatibility)]
    return constraints, objectives

choices = nsga2_search(pool, evaluate_build)
show_results_with_evidence_and_warnings(choices)
```

In the existing code, `WholePCProblem.evaluate_vector()` calls the compatibility
validator and scorer separately. The implementation optimizes price divided by
budget and negative index divided by 100, together with relative uncertainty
and the unknown-check count. The pseudocode omits these constant scale factors.
The main constraints cover budget, compatibility, minimum capacities and
availability of a positive performance prediction.

## How the score works

For a higher-is-better benchmark, a value equal to its reference is 100:

```text
relative index = 100 × predicted value / reference value
```

For a lower-is-better metric such as latency, the ratio is inverted. Reference
and prediction must use the same benchmark conditions. The active profile
combines relative indices with a weighted geometric mean. For example, the
current `balanced_compute` profile uses 15% CPU single-thread, 35% CPU
multi-thread, and 50% GPU compute. These are declared design preferences, not
weights learned from a whole-PC benchmark. RAM and storage are not included in
that particular profile's index.

## Training versus serving

Training is an offline workflow: `data/raw/` and `src/process/` prepare data;
`src/train/` produces models and evaluations; `src/model/weights/` contains
saved artifacts. The current application loads the selected CatBoost artifacts
at runtime. Transformer code and weights are retained for offline comparisons.
NSGA-II evolves part choices during a search; it does not update model weights.

The reported model errors vary by benchmark and hardware split. Experimental
prediction intervals are not a proven 90% guarantee for the combined PC index.
See `results/production_catboost_performance.csv` and `src/model/README.md`
for the deployed release and its evaluation limits.

## Test a rule without paid provider calls

From the repository root, with the project's Python environment activated:

```bash
python - <<'PY'
from Implementation.src.compatibility.validator import validate_build

result = validate_build(
    {"parts": {"CPU": {"socket": "AM5"},
               "Motherboard": {"socket": "LGA1700"}}},
    compatibility_policy="exploratory",
)
print(result["status"])
print(result["failures"])
PY
```

The expected result is `INCOMPATIBLE`, with `socket.cpu_motherboard` among the
failures. This synthetic input only tests a rule; it does not establish that a
complete build works. For more regression checks, install `pytest` in the
development environment and run:

```bash
PYTHONPATH="$PWD" python -m pytest -c /dev/null -p no:cacheprovider --import-mode=importlib -q \
  Implementation/tests/test_bios_compatibility_regression.py \
  Implementation/tests/test_storage_interface_regression.py \
  Implementation/tests/test_cooling_capacity_regression.py
```

These examples do not initiate shopping searches or require an API key. A
successful health check or rule test is not a complete online recommendation
test. Live search depends on provider access, network availability, and credits.
