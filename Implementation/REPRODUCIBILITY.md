# Training and inference contents

This directory contains the deployed CatBoost inference application and the
offline processing/training code used to compare Transformers and CatBoost.

## Included raw sources

Only sources used by the component experiments are committed:

1. Blender Open Data archive (`data/raw/blender/opendata-latest.zip`)
2. Cinebench R23 CPU benchmark table
3. Geekbench GPU API-score table
4. RAM benchmark table
5. SSD/HDD Disk Mark table
6. Intel/AMD CPU specification catalog
7. GPU specification catalog
8. OpenBenchmarking 2021 snapshot for exploratory comparison only

The local `data/raw/gpu_reference_specs_v3.csv` catalog supplements GPU physical
features used by both CatBoost and Transformer component experiments.

The 1.9 GB extracted Blender JSONL is intentionally excluded because it is a
duplicate of the committed ZIP. Processing reads the JSONL directly from the ZIP.
Downloaded tables retain their source metadata/manifests. Review the source terms
before redistributing the repository publicly.

## Data stages

- `data/raw/`: downloaded source archives/tables and provenance metadata.
- `data/processed/components_20261027/`: normalized component tables required by
  the current offline training pipeline.
- `results/experiments/validation/.../prepared_tasks/`: ten selected, fixed
  modeling tables used by the CatBoost training command.
- `results/production/catboost_components_20261026/`: minimized production
  bundle containing one seed and only inference-required artifacts.

## Main code

- `src/process/blender_transformer_data.py`: Blender ZIP-to-table processing.
- `src/process/catboost_datasets.py`: CatBoost task construction and feature joins.
- `src/model/blender_transformer_model.py`: earlier Transformer architecture.
- `src/train/blender_transformer_train.py`: earlier Blender Transformer training.
- `src/train/transformer_catboost_comparison.py`: Transformer/CatBoost comparison
  with hardware holdouts.
- `src/train/catboost_train.py`: selected CatBoost training.
- `src/train/catboost_report.py`: CatBoost evaluation report.
- `src/train/catboost_transformer_performance_graphs.py`: pandas/Matplotlib
  dataset coverage and model-performance graphs.
- `src/model/catboost_predict.py`: offline CatBoost inference.
- `src/model/component_transformer_model.py`: Transformer architecture used by
  the component comparison.
- `src/model/component_transformer_predict.py`: offline Transformer inference.
- `src/model/`: deployed CatBoost runtime and workload score.
- `src/api/` and `src/frontend/`: FastAPI and PHP application.

## Environment

From the repository root:

```bash
python -m venv .venv
.venv/bin/pip install -r Implementation/requirements.txt
```

## Rebuild the selected CatBoost models

```bash
.venv/bin/python -m Implementation.src.train.catboost_train \
  --prepared Implementation/results/experiments/validation/component_validation_20261026/prepared_tasks \
  --output Implementation/results/catboost_selected_new_run

.venv/bin/python -m Implementation.src.train.catboost_report \
  --output Implementation/results/catboost_selected_new_run
```

The command trains seeds 20261026, 20261027, and 20261028. The committed
production bundle contains only seed 20261026 to keep the repository small.

## Regenerate the performance graphs

The plotted metrics and generated figures are committed under
`results/reports/component_performance_20261028/`. Regenerate them from the
saved CSV values with:

```bash
.venv/bin/python -m Implementation.src.train.catboost_transformer_performance_graphs \
  --use-saved-dataset-overview --use-saved-model-performance
```

## Run the API and PHP frontend manually

```bash
.venv/bin/uvicorn Implementation.src.api.prediction_model_api:app \
  --host 127.0.0.1 --port 8000

PREDICTION_API_URL=http://127.0.0.1:8000 \
  php -S 127.0.0.1:8080 -t Implementation/src/frontend
```

## Outputs intentionally not committed

Validation experiments are generated folders containing split membership,
candidate checkpoints, training histories, held-out predictions, MAPE/rank/regret
tables, and per-run checkpoints. The compact comparison CSV files and four summary
figures are committed in `results/reports/`; the full per-seed validation folders
are not duplicated in Git.

Frontend screenshots are PNG files produced by browser smoke checks for desktop
and mobile layouts. They do not affect data processing, training, inference, or the
website and are therefore not committed.
