# Models and weights

This directory contains model architectures and versioned trained weights only.
HTTP endpoints live in `src/api`, inference orchestration in `src/runtime`, scoring
in `src/scorer`, and product-specification lookup in `src/catalog`.

## What I implemented

For the component-performance part of this project, I:

- prepared separate CPU, GPU, RAM, SSD, and HDD benchmark prediction tasks;
- compared CatBoost and Transformer models with hardware-model holdouts instead
  of randomly mixing rows from the same hardware across Train and Test;
- selected ten CatBoost targets for the current web application while retaining
  Transformer weights as research comparisons;
- kept different benchmark units separate, normalized predictions against fixed
  references, and combined normalized indices only in the workload scorer;
- added the official STREAM complete-system table as an external memory-bandwidth
  reference;
- extracted OpenBenchmarking RAMspeed and STREAM Dynamic as separate memory
  evaluation targets instead of merging them with PassMark RAM values;
- trained and evaluated an exploratory RAMspeed CatBoost model; and
- evaluated 90% plausible prediction ranges using five seeded,
  hardware-disjoint Train/Calibration/Test splits.

The additional RAMspeed model and prediction intervals are research results.
They have not replaced the ten deployed CatBoost models and are not yet returned
by the production API.

## Datasets used

The project uses benchmark-result tables as prediction targets and separate
specification catalogs as input features. A specification catalog does not
become a performance label, and a research-only dataset is not silently included
in the ten production models.

### Production target datasets

| Model output | Source dataset and external URL | Repository path | Role |
|---|---|---|---|
| CPU Blender samples/min | [Blender Open Data](https://opendata.blender.org/) | [raw archive](../../data/raw/blender/opendata-latest.zip), [processed CPU tables](../../data/processed/components_20261027/) | CPU rendering target |
| GPU Blender samples/min | [Blender Open Data](https://opendata.blender.org/) | [raw archive](../../data/raw/blender/opendata-latest.zip), [processed GPU tables](../../data/processed/components_20261027/) | Single-GPU rendering target |
| CPU Cinebench R23 single and multi | [CPU Benchmarks Compilation](https://www.kaggle.com/datasets/alanjo/cpu-benchmarks) | [CPU_r23_v2.csv](../../data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__cpu-benchmarks/extracted/CPU_r23_v2.csv) | CPU single- and multi-thread targets |
| GPU Geekbench 2022 | [GPU CUDA, Metal, OpenCL and Vulkan Scores](https://www.kaggle.com/datasets/alanjo/gpu-scores-with-cuda-metal-opencl-vulkan) | [GPU_scores_graphicsAPIs.csv](../../data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__gpu-scores-with-cuda-metal-opencl-vulkan/extracted/GPU_scores_graphicsAPIs.csv) | GPU compute target, conditioned on API backend |
| RAM latency, uncached read and write | [DDR2/DDR3/DDR4/DDR5 RAM Benchmarks](https://www.kaggle.com/datasets/alanjo/ddr2ddr3ddr4ddr5-ram-benchmarks) | [RAM_Benchmarks_megalist.csv](../../data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__ddr2ddr3ddr4ddr5-ram-benchmarks/extracted/RAM_Benchmarks_megalist.csv) | Three separate RAM targets |
| SSD and HDD Disk Mark | [SSD and HDD Benchmarks](https://www.kaggle.com/datasets/alanjo/ssd-and-hdd-benchmarks) | [SSD_HDD_benchmarks_v9.csv](../../data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__ssd-and-hdd-benchmarks/extracted/SSD_HDD_benchmarks_v9.csv) | Separate SSD and HDD targets |

The Blender archive declares CC0 in its included license. The Kaggle download
audit records the uploader-declared license as CC0 for the listed benchmark
tables, but the original upstream source rights were not independently
verified. Exact versions, hashes, download times, and table audits are stored in
[`download_audit.json`](../../data/raw/component_refresh/20261027T052243769228Z/download_audit.json).

### Specification feature catalogs

| Component | Source and external URL | Repository path | Fields used |
|---|---|---|---|
| CPU | [Intel and AMD processors](https://www.kaggle.com/datasets/fiftin/intel-and-amd-processors) | [extracted tables](../../data/raw/kaggle_additional/20261026T223403/fiftin__intel-and-amd-processors/extracted/) | Cores, threads, frequencies, caches, TDP and process node where an unambiguous model match exists |
| GPU | [GPUs Specs From 1986 to 2026](https://www.kaggle.com/datasets/ellimaaac/gpus-specs-from-1986-to-2026) | [gpu_1986-2026.csv](../../data/raw/kaggle_additional/20261026T223403/ellimaaac__gpus-specs-from-1986-to-2026/extracted/gpu_1986-2026.csv) | FP32 throughput, bandwidth, VRAM, shader/RT/Tensor counts, clock, TDP and architecture |
| GPU curated supplement | Project-maintained reference rows | [gpu_reference_specs_v3.csv](../../data/raw/gpu_reference_specs_v3.csv) | Missing GPU physical specifications and architecture labels |

Hardware names are used for unambiguous joins and holdout grouping, not as model
input features. Missing or conflicting specification matches remain missing
instead of being guessed from another performance score.

### Research and external-reference datasets

| Dataset | External URL | Repository path | Status |
|---|---|---|---|
| OpenBenchmarking 2021 snapshot | [Zenodo record 5535465](https://doi.org/10.5281/zenodo.5535465) | [merge.csv](../../data/raw/openbenchmarking_zenodo_5535465/merge.csv) | RAMspeed follow-up and exploratory suite models; not a production target |
| Official STREAM results | [STREAM site](https://www.cs.virginia.edu/stream/), [raw result table](https://www.cs.virginia.edu/stream/FTP/Tables/stream.csv) | External reference; not included in this minimal GitHub data bundle | Complete-system memory-bandwidth reference, not a retail DIMM target |

The Zenodo OpenBenchmarking snapshot does not declare an explicit license value
in its Rights field, so this project treats it as internal research evidence
until reuse rights are clarified. SPEC, MLPerf, marketplace data, and other
investigated sources are not training inputs for the ten selected production
models. Their access decisions and limitations are recorded in
[`BENCHMARK_DOWNLOAD_AUDIT.md`](../../data/raw/BENCHMARK_DOWNLOAD_AUDIT.md).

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

1. CatBoost has lower unknown-hardware test MAPE on 14 of the original 19-task
   comparison and on 8 of the 10 targets selected for the application. The two
   additional memory targets are separate follow-up experiments and do not
   change that historical comparison.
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

## Held-out hardware evaluation

This section reports two different experiments. The first compares model
architectures. The second calibrates CatBoost prediction ranges. Their values
must not be treated as one identical test run because they use different seeds
and different partition roles.

### Three-seed architecture comparison

This table uses the same unknown-hardware splits and three seeds from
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

### Five-seed CatBoost interval validation

This follow-up retrains CatBoost with five new deterministic seeds. Each seed
uses hardware-disjoint Train, Calibration, and Test partitions. The plausible
range columns are medians across seeds; coverage is the mean percentage of
unknown-hardware Test rows inside the calibrated range.

| Component | Predicted performance | 90% plausible range | Mean Test coverage |
|---|---|---:|---:|
| CPU | Blender CPU samples/min | prediction × 0.542–1.844 | 90.5% |
| CPU | Cinebench R23 multi | prediction × 0.740–1.351 | 92.6% |
| CPU | Cinebench R23 single | prediction × 0.866–1.155 | 89.7% |
| GPU | Blender GPU samples/min | prediction × 0.508–1.969 | 88.8% |
| GPU | Geekbench GPU 2022 | prediction × 0.638–1.568 | 93.0% |
| RAM | Latency* | prediction × 0.616–1.624 | 89.8% |
| RAM | Uncached read* | prediction × 0.675–1.483 | 89.5% |
| RAM | Write* | prediction × 0.648–1.544 | 89.9% |
| SSD | Disk Mark | prediction × 0.375–2.669 | 90.0% |
| HDD | Disk Mark | prediction × 0.624–1.602 | 89.6% |

This table answers a different question from the architecture table: it asks
how wide a CatBoost range must be to contain approximately 90% of unseen Test
outputs. It does not compare CatBoost with Transformer.

### Additional RAMspeed follow-up

OpenBenchmarking RAMspeed is kept separate because it has a different benchmark
definition and source-native unit.

| Model | Test MAPE | Median plausible range | Mean row coverage | Calibration limitation |
|---|---:|---:|---:|---|
| Experimental RAMspeed CatBoost | 15.74% | prediction × 0.674–1.483 | 88.54% | As few as 10 groups; seed coverage 69.23–100% |

The RAMspeed error is promising, but the Calibration sample is too small for a
stable 90% range. It is not included in the deployed RAM score.

## How multiple datasets are combined

Each benchmark dataset has its own prediction target. For example, the
Cinebench model predicts Cinebench points, the Blender model predicts Blender
samples/minute, and the RAMspeed experiment predicts its source-native value.
Their raw outputs are not directly averaged because they use different units,
versions, settings, and hardware populations.

```text
Hardware specifications
  -> one model per benchmark target
  -> native benchmark predictions
  -> normalize each prediction against a matching fixed reference (100)
  -> combine normalized indices with workload-specific weights
```

The final aggregation is performed by `src/scorer/component_scoring.py`. It uses
a weighted geometric mean of positive normalized indices. This keeps every
model independently auditable and avoids treating unrelated raw benchmark
numbers as though they were on the same scale.

### Additional memory evidence

| Source/target | Evidence | Current use |
|---|---:|---|
| Official STREAM complete-system results | 1,018 rows | External memory-bandwidth reference only |
| OpenBenchmarking RAMspeed 2021 | 99 rows, 80 configuration groups | Separate experimental CatBoost evaluation |
| OpenBenchmarking STREAM Dynamic 2021 | 11 rows, 10 configuration groups | Too small for reliable three-way calibration |

Official STREAM does not provide enough retail DIMM identity, timings,
motherboard, channel topology, and host information for the deployed DIMM-level
predictor. It is therefore not mixed into the PassMark RAM targets.

The RAMspeed follow-up produced `15.74%` mean unknown-configuration Test MAPE
across five seeds. However, a Calibration partition contained as few as ten
independent groups, and hardware-level interval coverage varied from `60%` to
`100%`. I therefore kept it as research evidence instead of adding it to the
production RAM score.

## How the five-seed 90% ranges were calculated

For every seed, canonical hardware groups were assigned to three disjoint
partitions:

```text
64% Train       -> model fitting only
16% Calibration -> finite-sample 90th-percentile error only
20% Test        -> final coverage measurement only
```

The Calibration score is absolute log error. This creates a multiplicative
range that remains positive:

```text
error = abs(log(measured) - log(predicted))
range = [prediction / exp(q90), prediction * exp(q90)]
```

The reported factors in the held-out evaluation table are medians across seeds
`20261104` through `20261108`. They are plausible ranges, not a guarantee that
every seed or every new hardware generation achieves exactly 90% coverage. CPU
single-thread and GPU
Blender have substantial split variation. SSD reaches approximately 90%
average coverage only with a very wide interval. Conservative intervals that
cover every Blender context for one hardware model are even wider and are not
yet useful for EA ranking.

The production weight bundles do not currently include `uncertainty.json`.
Before exposing ranges through the API, the interval policy should be frozen and
evaluated on a new untouched hardware release. The recommendation system must
also decide whether the EA optimizes the point prediction, the conservative
lower bound, or both as separate objectives.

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
