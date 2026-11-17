# Dataset and model performance graphs

The five-seed Train/Calibration/Test 90% prediction-interval experiment is
documented in
[`uncertainty/catboost_conformal_20261104/README.md`](uncertainty/catboost_conformal_20261104/README.md).
It reports both exploratory per-context intervals and conservative
hardware-group intervals; these intervals are evaluation artifacts and are not
yet returned by the production API.

The added OpenBenchmarking RAMspeed target has its own research-only evaluation
in
[`uncertainty/ram_openbenchmarking_conformal_20261104/README.md`](uncertainty/ram_openbenchmarking_conformal_20261104/README.md).
It remains separate from the deployed PassMark RAM targets.

These figures were generated with pandas plotting and Matplotlib from completed
held-out-hardware experiments. They summarize 19 prediction tasks.

- `dataset_coverage.png`: row count and independent hardware-group count.
- `unknown_hardware_mape.png`: CatBoost, Transformer and context-median test MAPE.
- `unknown_hardware_ranking.png`: CatBoost and Transformer Spearman ranking quality.
- `production_catboost_error.png`: validation, test and p95 errors for deployed targets.
- `dataset_overview.csv`: dataset size, contexts and target-distribution summary.
- `model_performance.csv`: complete test metrics used by the comparison figures.
- `best_model_by_dataset.csv`: lower-MAPE learned model for each task.
- `production_catboost_performance.csv`: deployed CatBoost metrics.

## Dataset coverage

![Dataset coverage](dataset_coverage.png)

Rows can repeat the same hardware across Blender scenes, operating systems, or
benchmark contexts. `hardware_groups` in `dataset_overview.csv` is the more useful
independence count.

## Unknown-hardware MAPE

![Unknown-hardware MAPE](unknown_hardware_mape.png)

## Unknown-hardware ranking

![Unknown-hardware ranking](unknown_hardware_ranking.png)

## Deployed CatBoost error

![Production CatBoost error](production_catboost_error.png)

| Component | Target | Test MAPE | Test p95 APE | Spearman |
|---|---|---:|---:|---:|
| CPU | Blender CPU (samples/min) | 46.34% | 73.38% | 0.923 |
| CPU | Cinebench R23 multi | 9.52% | 27.47% | 0.930 |
| CPU | Cinebench R23 single | 5.79% | 13.51% | 0.896 |
| GPU | Blender GPU (samples/min) | 60.85% | 201.32% | 0.934 |
| GPU | GPU Geekbench 2022 | 20.36% | 48.45% | 0.977 |
| RAM | RAM latency* | 21.77% | 55.04% | 0.613 |
| RAM | RAM uncached read* | 20.37% | 66.55% | 0.848 |
| RAM | RAM write* | 22.84% | 68.76% | 0.865 |
| SSD | SSD Disk Mark | 46.83% | 148.36% | 0.746 |
| HDD | HDD Disk Mark | 22.99% | 59.53% | 0.839 |

Regenerate the committed figures without rebuilding datasets or retraining:

```bash
python -m Implementation.src.train.catboost_transformer_performance_graphs \
  --use-saved-dataset-overview --use-saved-model-performance
```

CatBoost has the lower test MAPE on 14 tasks and
Transformer on 5 tasks. This is not a universal
winner count: every task has a different benchmark, unit, population and evidence
coverage. MAPE is lower-is-better; Spearman is higher-is-better. Dataset row count
is not model accuracy, and p95 should be checked before using an average error.

## Why CatBoost is deployed

CatBoost has lower MAPE on 8 of the 10 targets selected for the application,
including both Cinebench R23 targets and Geekbench GPU 2022. It also has the
complete production runtime for condition-aware references, warnings, caching,
scoring, and API responses. One production architecture keeps the initial web
deployment simpler and easier to audit.

Transformer remains competitive and is better on the selected Blender GPU and
RAM-latency comparisons. Therefore, the deployment decision is a conservative
baseline rather than a claim that CatBoost always wins. A per-target hybrid is a
reasonable future experiment, but architecture selection must use validation or
nested cross-validation rather than choosing winners from this final test graph.
