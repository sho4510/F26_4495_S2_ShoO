# Models and weights

This directory contains model architectures and versioned trained weights only.
HTTP endpoints live in `src/api`, inference orchestration in `src/runtime`, scoring
in `src/scorer`, and product-specification lookup in `src/catalog`.

## Files

- `transformer_model.py`: Transformer architectures used by the component and
  earlier Blender experiments. It is a model definition, not an HTTP API.
- `weights/catboost_components/`: deployed CatBoost bundle. Each task's
  `production/` directory contains `catboost.cbm`, `encoder.json`,
  `model_info.json`, and `references.json`.
- `weights/transformer_components/`: representative Transformer comparison
  bundles for the same ten component targets. Each task's `comparison/`
  directory contains `transformer.pt`, `encoder.json`, and `model_info.json`.

`catboost.cbm` and `transformer.pt` are the trained weights. The JSON files are
required to reproduce input encoding, benchmark context, units, and model shape.

### CatBoost artifact files

Each `catboost_components/<task>/production/` directory contains four files:

- `catboost.cbm`: CatBoost's binary model format. It stores the trained decision
  trees and leaf values used for inference. It is not a dataset and is not meant
  to be edited as text.
- `encoder.json`: Describes how raw specification fields must be prepared before
  inference. It records numeric columns, categorical columns, scaling statistics,
  missing-value handling, and known category values.
- `model_info.json`: Human-readable metadata about the model, including its task,
  predicted metric, component, benchmark, unit, score direction, training seed,
  hyperparameters, supported numeric ranges, and feature names. The seed remains
  here for reproducibility even though it was removed from directory names.
- `references.json`: Stores the fixed reference value for each supported benchmark
  condition. The scorer compares a prediction with the matching reference to
  create an index where `100` means equal to the reference. It is not another
  trained model and does not contain every SSD, CPU, or GPU score.

For example, the SSD reference is `3536` PassMark Disk Mark points for the
recorded benchmark context. A predicted value of `5304` under that same context
would produce a relative metric score of `150`.

### Transformer artifact files

Each `transformer_components/<task>/comparison/` directory contains three files:

- `transformer.pt`: A PyTorch `state_dict` containing learned Transformer
  parameters. It needs the `PerformanceModel` architecture in
  `transformer_model.py`; it is not a complete standalone application.
- `encoder.json`: Defines numeric and categorical input columns, normalization
  statistics, and category vocabularies. It serves the same input-preparation
  purpose as the CatBoost encoder, but its category IDs are consumed by PyTorch
  embedding layers.
- `model_info.json`: Records the Transformer shape, training seed, target
  normalization values, training duration, selected epoch, device, parameter
  count, benchmark, unit, and score direction. `target_log_mean` and
  `target_log_scale` are required to convert the model output back to the native
  benchmark scale.

The Transformer bundles do not contain `references.json` because they are
offline comparison artifacts and are not used by the production scoring API.
`runtime/transformer_cli.py` loads them when a research prediction is needed.
The training seed remains in `model_info.json` for reproducibility but is no
longer part of the directory name.

## Why the production API currently uses CatBoost

Transformer is not considered a bad model. The current all-CatBoost release is
a conservative engineering baseline for these reasons:

1. CatBoost has lower unknown-hardware test MAPE on 14 of all 19 research tasks
   and on 8 of the 10 targets selected for the application.
2. The inputs are heterogeneous tabular specifications with missing values and
   categorical fields. CatBoost produced strong results on these small-to-medium
   tabular datasets without requiring a neural inference path in the web API.
3. The CatBoost runtime already provides the complete production path: input
   validation, encoding, benchmark-condition references, range warnings,
   prediction caching, component scoring, and FastAPI integration.
4. Using one architecture for the first production release reduces deployment
   complexity. The web request path does not need to construct PyTorch models or
   maintain a second inference implementation.
5. CatBoost is clearly stronger on important selected CPU and GPU-compute tasks,
   including Cinebench R23 multi, Cinebench R23 single, and Geekbench GPU 2022.

This is not evidence that CatBoost is universally superior. Transformer has
lower MAPE for the selected Blender GPU target (`27.57%` versus `36.77%`) and RAM
latency (`20.52%` versus `22.23%`). The saved Transformer artifacts are retained
for that reason.

A future hybrid release could select an architecture per target. That selection
must be made using validation data or nested cross-validation and then evaluated
once on untouched hardware. Selecting winners directly from the final test graph
would leak test information and overstate expected production accuracy.

## Held-out hardware accuracy

The table uses the same unknown-hardware splits and three seeds from
`results/model_performance.csv`. MAPE is lower-is-better. Spearman is
higher-is-better and measures ranking, not absolute-score accuracy.

| Component | Predicted performance | CatBoost MAPE | Transformer MAPE | CatBoost Spearman | Transformer Spearman |
|---|---|---:|---:|---:|---:|
| CPU | Blender CPU samples/min | 47.88% | 48.52% | 0.915 | 0.912 |
| CPU | Cinebench R23 multi | 10.28% | 17.77% | 0.950 | 0.864 |
| CPU | Cinebench R23 single | 5.96% | 7.19% | 0.876 | 0.781 |
| GPU | Blender GPU samples/min | 36.77% | 27.57% | 0.963 | 0.967 |
| GPU | Geekbench GPU 2022 | 23.73% | 34.61% | 0.976 | 0.960 |
| RAM | Latency* | 22.23% | 20.52% | 0.606 | 0.597 |
| RAM | Uncached read* | 20.72% | 21.04% | 0.853 | 0.851 |
| RAM | Write* | 22.14% | 22.97% | 0.869 | 0.865 |
| SSD | Disk Mark | 44.76% | 45.78% | 0.761 | 0.739 |
| HDD | Disk Mark | 24.41% | 26.36% | 0.827 | 0.778 |

`*` RAM source-native units remain unverified. The comparison table is research
evidence, not a claim that one architecture wins every workload. The deployed
CatBoost release uses seed 20261026; its release-specific results are documented
in `results/README.md`.

## Runtime flow

```text
prediction_model_api.py
  -> runtime/model_inference.py
  -> model/weights/catboost_components/<task>/production/catboost.cbm
  -> scorer/component_scoring.py
```

`runtime/catboost_cli.py` is a thin CLI: it only reads a CSV, calls the shared
`predict_rows()` function, and writes a CSV. It does not contain another copy of
the CatBoost preprocessing or prediction logic.
