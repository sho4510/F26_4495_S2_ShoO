# Models and weights

This directory contains model architectures and versioned trained weights only.
HTTP endpoints live in `src/api`, inference orchestration in `src/runtime`, scoring
in `src/scorer`, and product-specification lookup in `src/catalog`.

## What was implemented

The component-performance and recommendation pipeline now:

- prepares separate CPU, GPU, RAM, SSD, and HDD benchmark targets;
- evaluates CatBoost and Transformer with hardware-model holdouts instead of
  randomly splitting repeated rows from the same hardware;
- deploys ten CatBoost targets while retaining Transformer comparison weights;
- normalizes source-specific benchmark predictions against fixed references
  before combining them with explicit workload weights;
- returns experimental 90% plausible intervals calibrated on hardware-disjoint
  Train, Calibration, and Test partitions;
- validates physical compatibility before accepting a complete PC build; and
- passes compatible candidate builds to NSGA-II to optimize price, predicted
  performance, and prediction uncertainty.

The point predictions and intervals are model estimates, not measured universal
whole-PC benchmark results. Blender GPU and SSD errors remain large enough that
their intervals and ranking metrics must be considered with the point value.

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
   newly prepared OpenBenchmarking memory targets are separate follow-up
   experiments and do not change that historical comparison.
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

### How to interpret the accuracy table

- **MAPE** is the mean absolute percentage difference between prediction and
  measurement. A CatBoost MAPE of `10.28%` for Cinebench R23 multi means that
  the absolute error averaged about 10.28% across that held-out test, not that
  every CPU prediction is within 10.28%.
- **Spearman** measures rank agreement. A high value can be useful to an EA that
  must rank candidates even when absolute values remain imperfect.
- Hardware identity groups, not randomly selected rows, are held out. Repeated
  Blender scenes or benchmark contexts for one CPU/GPU therefore cannot be split
  across Train and Test.
- Metrics from different rows must not be compared as if they shared one test
  population. For example, `5.96%` Cinebench CPU MAPE and `44.76%` SSD MAPE use
  different hardware, features, targets and sample sizes.
- The table is the frozen three-seed research comparison in
  `results/model_performance.csv`. Adding a separate dataset does not change
  these values until the affected task is rebuilt, both architectures are
  retrained, and the same untouched hardware Test groups are evaluated again.
- Blender CPU/GPU, SSD and some RAM targets have large absolute errors. The API
  therefore returns experimental 90% plausible intervals, and NSGA-II treats
  uncertainty as a separate objective rather than hiding it inside the workload
  weights.

### Exact deployed CatBoost release accuracy

The API loads one production CatBoost bundle, not the mean of three research
seeds. The following values come from
`results/production_catboost_performance.csv` for that deployed release. Test
MAPE and p95 APE are lower-is-better; Spearman is higher-is-better.

| Component | Deployed target | Test MAPE | Test p95 APE | Spearman |
|---|---|---:|---:|---:|
| CPU | Blender CPU samples/min | 46.34% | 73.38% | 0.923 |
| CPU | Cinebench R23 multi | 9.52% | 27.47% | 0.930 |
| CPU | Cinebench R23 single | 5.79% | 13.51% | 0.896 |
| GPU | Blender GPU samples/min | 60.85% | 201.32% | 0.934 |
| GPU | Geekbench GPU 2022 | 20.36% | 48.45% | 0.977 |
| RAM | Latency* | 21.77% | 55.04% | 0.613 |
| RAM | Uncached read* | 20.37% | 66.55% | 0.848 |
| RAM | Write* | 22.84% | 68.76% | 0.865 |
| SSD | Disk Mark | 46.83% | 148.36% | 0.746 |
| HDD | Disk Mark | 22.99% | 59.53% | 0.839 |

The large Blender GPU and SSD p95 errors mean that some held-out devices are far
outside the average error. Use the returned interval and ranking evidence; do
not treat a point prediction as a measured benchmark result. The research table
above remains useful for architecture comparison, while this deployed table is
the more relevant statement about the running API.

## Dataset lineage and original sources

“Dataset source” and “benchmark owner” are not always the same. Most component
tables were retained from CC0 Kaggle packages that republished aggregate
benchmark results. Blender was downloaded directly from Blender Open Data. The
table below identifies both layers so that a Kaggle snapshot is not mistaken for
an official benchmark-owner export.

| Deployed target | Dataset package actually used | Upstream benchmark/result source | Local retained data |
|---|---|---|---|
| Blender CPU/GPU samples per minute | [Blender Open Data](https://opendata.blender.org/) direct download | [Blender Benchmark and score definition](https://opendata.blender.org/about/) | `data/raw/blender/opendata-latest.zip`; processed `data/processed/components_20261027/blender_*_samples_per_minute.csv.gz` |
| Cinebench R23 single/multi | [Kaggle CPU Benchmarks Compilation](https://www.kaggle.com/datasets/alanjo/cpu-benchmarks), `CPU_r23_v2.csv` | [Maxon Cinebench](https://www.maxon.net/en/cinebench); the retained target is specifically R23 | `data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__cpu-benchmarks/` |
| Geekbench 5 GPU compute by CUDA/Metal/OpenCL/Vulkan | [Kaggle GPU CUDA/Metal/OpenCL/Vulkan Scores](https://www.kaggle.com/datasets/alanjo/gpu-scores-with-cuda-metal-opencl-vulkan), `GPU_scores_graphicsAPIs.csv` | [Geekbench 5 Compute Browser](https://browser.geekbench.com/v5/compute) and [Geekbench 5 compute workload specification](https://www.geekbench.com/doc/geekbench5-compute-workloads.pdf) | `data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__gpu-scores-with-cuda-metal-opencl-vulkan/` |
| PassMark RAM latency/read/write | [Kaggle DDR2/DDR3/DDR4/DDR5 RAM Benchmarks](https://www.kaggle.com/datasets/alanjo/ddr2ddr3ddr4ddr5-ram-benchmarks), `RAM_Benchmarks_megalist.csv` | [PassMark PerformanceTest memory suite](https://www.passmark.com/products/performancetest/) | `data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__ddr2ddr3ddr4ddr5-ram-benchmarks/` |
| PassMark SSD/HDD Disk Mark | [Kaggle SSD and HDD Benchmarks](https://www.kaggle.com/datasets/alanjo/ssd-and-hdd-benchmarks), `SSD_HDD_benchmarks_v9.csv` | [PassMark PerformanceTest disk suite](https://www.passmark.com/products/performancetest/) | `data/raw/component_refresh/20261027T052243769228Z/kaggle/alanjo__ssd-and-hdd-benchmarks/` |
| CPU physical features | [Kaggle Intel and AMD Processors](https://www.kaggle.com/datasets/fiftin/intel-and-amd-processors) | Dataset claims Intel/AMD official-site collection; values remain reference candidates rather than manufacturer verification | `data/raw/kaggle_additional/20261026T223403/fiftin__intel-and-amd-processors/` |
| GPU physical features | [Kaggle GPUs Specs From 1986 to 2026](https://www.kaggle.com/datasets/ellimaaac/gpus-specs-from-1986-to-2026) plus the retained v3 seed catalog | Specification join only; not a benchmark target | `data/raw/kaggle_additional/20261026T223403/ellimaaac__gpus-specs-from-1986-to-2026/` and `data/raw/gpu_reference_specs_v3.csv` |
| Experimental RAMspeed | [Zenodo OpenBenchmarking/Phoronix snapshot, DOI 10.5281/zenodo.5535465](https://zenodo.org/records/5535465) | [OpenBenchmarking RAMspeed profile](https://openbenchmarking.org/test/pts/ramspeed) | `data/raw/openbenchmarking_zenodo_5535465/merge.csv`; processed `data/processed/additional_memory_20261104/ram_openbenchmarking_ramspeed_2021.csv.gz` |
| External STREAM reference | [University of Virginia STREAM public table](https://www.cs.virginia.edu/stream/) | [STREAM reference and byte-counting definition](https://www.cs.virginia.edu/stream/ref.html) | `data/raw/stream_official/stream.csv`; not used to fit a deployed model |

The source package metadata and licenses are retained beside each Kaggle ZIP as
`metadata.json` and `manifest.json`. The reproducible task construction and
source audit are implemented in `src/process/catboost_datasets.py`. Dataset
descriptions are evidence about provenance, not independent verification that
every republished score or physical specification is correct.

## How each benchmark is measured

Use the exact benchmark version, test context and device selection recorded by
the target. Scores from different major versions or APIs are different targets.
For a new collection, record software version, OS, driver, backend/API, power
limits, cooling state and at least three repeated runs; the project convention
is to store the median while retaining the individual measurements.

| Benchmark target | What it measures | Reproduction procedure and required context |
|---|---|---|
| Blender CPU/GPU samples/min | Cycles path-tracing samples completed per minute; higher is better | Use the official Blender Benchmark launcher, select exactly one CPU or GPU device, and run the official scenes. Keep Blender version, scene and script checksums, backend and OS fixed. The official site also documents an offline command. This project predicts per-scene samples/min and groups/medians measurements by hardware, context and OS. |
| Blender legacy render seconds | Time to complete a recorded Blender scene; lower is better | Use the exact Blender build, scene, script checksum, backend and device recorded by the row. This remains a research target and is not mixed numerically with samples/min. |
| Cinebench R23 single | R23 CPU render score using one core/thread path; higher is better | Run the **R23** CPU Single Core test and record its points. Record the exact R23 build and test duration. Do not substitute Cinebench 2024/2026 or compare their scores: Maxon explicitly changes workloads and score ranges between releases. |
| Cinebench R23 multi | R23 CPU render score using the configured CPU threads; higher is better | Run the **R23** CPU Multi Core test with the default comparable configuration, record points and thread count, and keep power/cooling settings stable. The retained table is an aggregate snapshot, so a new measurement is a new versioned observation rather than proof of exact historical reproduction. |
| Geekbench 5 GPU compute | Compute-workload score for one API; higher is better | Run the Geekbench 5 Compute Benchmark, select one API (`CUDA`, `Metal`, `OpenCL` or `Vulkan`) and record the API-specific score. Never compare or average different APIs without retaining the API as context. The retained Kaggle package says each GPU/API value averages at least five uploaded Geekbench 5 results. |
| PassMark RAM read/write/latency | Memory-subsystem uncached read, write and latency behavior | Run the standard memory suite in the exact PerformanceTest release and record the individual uncached-read, write and latency results. The retained 2022 table omits exact benchmark version and host CPU/channel/timing details, so this project labels its native units unverified and does **not** claim that a current run is strictly comparable. |
| PassMark Disk Mark | Aggregate storage performance from sequential and random/IOPS tests; higher is better | Run the standard Disk suite against the selected drive and record Disk Mark plus the individual sequential/read-write and random/IOPS results. Record PerformanceTest version, drive firmware, capacity, interface, cache policy and free-space state. The retained snapshot omits benchmark version, so current measurements must be stored as a new context. |
| OpenBenchmarking RAMspeed | System-memory throughput under a selected RAMspeed configuration; higher is better | Install Phoronix Test Suite and run `phoronix-test-suite benchmark ramspeed`. Record the exact profile version (the retained profile line is `pts/ramspeed`), compiler flags, operation/data type, module population, CPU and motherboard. This target is research-only because the 2021 snapshot lacks enough host detail. |
| STREAM | Sustainable memory bandwidth for Copy, Scale, Add and Triad kernels | Build and run the official STREAM source with arrays much larger than cache. STREAM reports Copy/Scale/Add/Triad bandwidth and normally retains the best of repeated trials. Record compiler/options, array size, threads, sockets and memory topology. It is currently external validation only, not a DIMM-model training target. |

PassMark’s current documentation describes CPU, memory and disk as suites of
multiple subtests. That explains the benchmark meaning but does not recover the
missing version/configuration of the retained 2022 aggregate tables. The README
therefore distinguishes “how to make a new controlled measurement” from “how
the historical aggregate was produced.”

## Multiple datasets and score integration

Different benchmark datasets are modeled as separate targets. A model trained
on Cinebench predicts Cinebench points, a Blender model predicts Blender
samples/minute, and a RAMspeed model predicts its own source-native value. Raw
values from different benchmarks are never averaged because their units,
versions, settings, and hardware populations differ.

```text
Hardware specifications
  -> one model per benchmark target
  -> native benchmark predictions
  -> normalize each prediction against a matching fixed reference (100)
  -> combine normalized indices with workload weights
```

The final combination is handled by `src/scorer/component_scoring.py`, not by
the model files in this directory. It uses a weighted geometric mean of positive
normalized indices. Therefore, "multiple datasets" means multiple independently
auditable predictions followed by reference normalization; it does not mean
concatenating unrelated target columns or taking a simple arithmetic average.

For a higher-is-better benchmark:

```text
normalized score = 100 × prediction / matching reference
```

For latency or render time, where lower is better:

```text
normalized score = 100 × matching reference / prediction
```

The workload total is:

```text
total = 100 × product((normalized score / 100) ^ workload weight)
```

Current primary workload weights are fixed before EA optimization:

| Profile | Metrics and weights |
|---|---|
| `balanced_compute` | 15% CPU single + 35% CPU multi + 50% GPU compute |
| `cpu_compute` | 30% CPU single + 70% CPU multi |
| `cpu_render` | 100% Blender CPU samples/min |
| `gpu_render` | 100% Blender GPU samples/min |
| `full_components_experimental` | 6% CPU single + 14% CPU multi + 50% GPU compute + 6% RAM read + 6% RAM write + 3% inverse RAM latency + 15% SSD Disk Mark |

The deployed RAM component is 40% read, 40% write and 20% inverse latency. The
future `RAM_with_ramspeed_experimental` definition is 30% read, 30% write, 15%
inverse latency and 25% RAMspeed, but it remains unavailable until a production
RAMspeed model exists. The deployed `40:40:20` is exactly `30:30:15`
renormalized over the three currently available signals.

Model MAPE does not determine workload importance. Accuracy is represented by
the prediction interval and by a separate NSGA-II uncertainty objective. The API
also returns `equal_weight_sensitivity_score`, which recomputes the same required
metrics with equal weights. A large difference from the primary score indicates
weight sensitivity; it does not replace the selected workload score. If a
required metric is missing, the scorer returns no total instead of silently
redistributing its weight.

The newly added memory sources are:

| Source/target | Evidence | Current use |
|---|---:|---|
| Official STREAM complete-system table | 1,018 rows | External memory-bandwidth reference only |
| OpenBenchmarking RAMspeed 2021 | 99 rows, 80 configuration groups | Separate experimental CatBoost evaluation |
| OpenBenchmarking STREAM Dynamic 2021 | 11 rows, 10 configuration groups | Too small for reliable three-way calibration |

Official STREAM results do not provide enough retail DIMM identity, timings,
motherboard, channel topology, and host details for the deployed DIMM predictor.
They are intentionally not mixed into the PassMark RAM targets. Source and hash
metadata are stored under `data/raw/stream_official/`; normalized follow-up
tables are under `data/processed/additional_memory_20261104/`.

The OpenBenchmarking RAMspeed experiment produced `15.74%` mean unknown-
configuration Test MAPE across five seeds. Its Calibration partition contained
as few as ten independent groups, however, and hardware-level coverage ranged
from `60%` to `100%`. It is therefore not registered in the production runtime
or included in the RAM component score. The experiment stores evaluation
predictions rather than a deployable production weight bundle.

## Experimental 90% prediction intervals

The new interval experiment uses three disjoint partitions for every seed:

```text
64% Train       -> fit the model only
16% Calibration -> calculate the finite-sample 90th-percentile error
20% Test        -> evaluate coverage once
```

Canonical hardware groups, rather than individual rows, are assigned to
partitions. Five deterministic random seeds (`20261104` through `20261108`) were
used. The calibration score is absolute log error, producing a multiplicative
interval:

```text
error = abs(log(measured) - log(predicted))
interval = [prediction / exp(q90), prediction * exp(q90)]
```

The factors below are the medians across seeds for one retained benchmark
context. Coverage is the mean unknown-hardware Test coverage across the five
seeds.

| Metric | Plausible interval | Mean Test coverage |
|---|---:|---:|
| CPU Blender render | prediction × 0.542–1.844 | 90.5% |
| GPU Blender render | prediction × 0.508–1.969 | 88.8% |
| CPU Cinebench multi | prediction × 0.740–1.351 | 92.6% |
| CPU Cinebench single | prediction × 0.866–1.155 | 89.7% |
| GPU Geekbench compute | prediction × 0.638–1.568 | 93.0% |
| RAM latency | prediction × 0.616–1.624 | 89.8% |
| RAM read | prediction × 0.675–1.483 | 89.5% |
| RAM write | prediction × 0.648–1.544 | 89.9% |
| SSD Disk Mark | prediction × 0.375–2.669 | 90.0% |
| HDD Disk Mark | prediction × 0.624–1.602 | 89.6% |

These are plausible ranges, not a claim that every random split has exactly 90%
coverage. CPU single-thread and GPU Blender have substantial seed variation.
SSD reaches approximately 90% average coverage only with a very wide interval.
When every Blender context for one hardware model must be covered, the intervals
become much wider, so those conservative intervals are not yet useful for EA
ranking.

The complete results are in
[`results/uncertainty/catboost_conformal_20261104`](../../results/uncertainty/catboost_conformal_20261104/README.md),
and the RAMspeed follow-up is in
[`results/uncertainty/ram_openbenchmarking_conformal_20261104`](../../results/uncertainty/ram_openbenchmarking_conformal_20261104/README.md).
The reproducible training/calibration entry point is
`src/train/catboost_conformal.py`.

The production API now returns experimental model-matched intervals from an
`uncertainty.json` file in every deployed CatBoost task bundle. The runtime
verifies that the model SHA-256 recorded by the interval artifact matches the
loaded `catboost.cbm`. It returns a practical row-level interval and a wider
hardware-level conservative interval. The scorer propagates both through the
same reference normalization and weighted geometric mean used by the point score.

These deployed intervals are **retrospective split-conformal diagnostics**. The
current production model was originally fit on its Train and Validation rows, so
the saved production Test predictions were divided by hardware group into a new
Calibration subset and an Audit subset. This avoids calibrating and auditing on
the same rows, but the historical Test release was already inspected during model
development. Therefore the API labels these ranges experimental rather than
claiming a prospective 90% guarantee. A new untouched hardware release is still
required for that stronger claim.

The reproducible deployment calibration entry point is
`src/train/calibrate_production_uncertainty.py`; its task summary is stored in
`model/weights/catboost_components/uncertainty_summary.csv`.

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
