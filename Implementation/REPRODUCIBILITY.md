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
- `src/model/weights/catboost_components/`: minimized production
  CatBoost bundle.
- `src/model/weights/transformer_components/`: representative
  Transformer weights for the
  same ten targets.

## Main code

- `src/process/blender_transformer_data.py`: Blender ZIP-to-table processing.
- `src/process/catboost_datasets.py`: CatBoost task construction and feature joins.
- `src/model/transformer_model.py`: component and earlier Blender Transformer
  architectures.
- `src/train/blender_transformer_train.py`: earlier Blender Transformer training.
- `src/train/transformer_catboost_comparison.py`: Transformer/CatBoost comparison
  with hardware holdouts.
- `src/train/catboost_train.py`: selected CatBoost training.
- `src/train/catboost_report.py`: CatBoost evaluation report.
- `src/train/catboost_transformer_performance_graphs.py`: pandas/Matplotlib
  dataset coverage and model-performance graphs.
- `src/runtime/model_inference.py`: shared CatBoost preprocessing, inference,
  multi-model orchestration, and build evaluation.
- `src/runtime/catboost_cli.py`: thin CSV command-line wrapper.
- `src/runtime/transformer_cli.py`: offline Transformer CSV inference.
- `src/scorer/component_scoring.py`: normalized component and workload score.
- `src/catalog/feature_catalog.py`: product-title to local-specification matching.
- `src/api/` and `src/frontend/`: FastAPI and PHP application.

## Environment

Runtime dependencies are listed in `requirements.txt`. Training and some
comparison scripts also need additional research packages (for example PyTorch,
scikit-learn, and Matplotlib) that are not all included in the runtime list.
The runtime requirements pin direct dependencies, not a complete transitive lock.

## Rebuild the selected CatBoost models

```bash
.venv/bin/python -m Implementation.src.train.catboost_train \
  --prepared Implementation/results/experiments/validation/component_validation_20261026/prepared_tasks \
  --output Implementation/results/catboost_selected_new_run

.venv/bin/python -m Implementation.src.train.catboost_report \
  --output Implementation/results/catboost_selected_new_run
```

The command trains seeds 20261026, 20261027, and 20261028. The committed
CatBoost bundle contains only seed 20261026 to keep the repository small.

## Regenerate the performance graphs

The plotted metrics, generated figures, and explanation are committed directly
under `results/`. Regenerate them from the saved CSV values with:

```bash
.venv/bin/python -m Implementation.src.train.catboost_transformer_performance_graphs \
  --use-saved-dataset-overview --use-saved-model-performance
```

## Run the API and PHP frontend manually

```bash
.venv/bin/uvicorn Implementation.src.api.prediction_model_api:app \
  --host 127.0.0.1 --port 8000
```

In a second terminal, set a local PIN and start the frontend from the
repository root:

```bash
export APP_PIN='choose-a-local-pin'
PREDICTION_API_URL=http://127.0.0.1:8000 \
  php -d allow_url_fopen=1 -S 127.0.0.1:8080 -t Implementation/src/frontend
```

Open `http://localhost:8080/` and enter the local PIN. The default local
candidate provider cannot discover unseen products; online search requires an
appropriately configured provider and may consume credits.

## Outputs intentionally not committed

Validation experiments are generated folders containing split membership,
candidate checkpoints, training histories, held-out predictions, MAPE/rank/regret
tables, and per-run checkpoints. The compact comparison CSV files and four summary
figures are committed directly in `results/`; the full per-seed validation folders
are not duplicated in Git.

Frontend screenshots are PNG files produced by browser smoke checks for desktop
and mobile layouts. They do not affect data processing, training, inference, or the
website and are therefore not committed.
