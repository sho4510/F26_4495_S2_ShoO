# Offline component validation and Transformers

This package uses downloaded local data only. It does not fetch websites.

The selected CatBoost release, per-component inference and versioned build-score
functions are documented in [CATBOOST_JP.md](CATBOOST_JP.md). That workflow trains
and validates CatBoost without retraining the Transformer experiments below.

## Experiments

- CPU: Blender scene throughput/time, PassMark CPU Mark/single-thread, Cinebench
  R23 single/multi, historical PassMark ratings, conditional OpenBenchmarking suites.
- GPU: Blender scene throughput/time, PassMark G3D/G2D, two separate Geekbench GPU
  snapshots with API as a condition.
- RAM: three independently trained Transformers for latency, uncached read, write.
- SSD: an independent Transformer for PassMark Disk Mark. HDD is a separate task.

Raw product names are grouping/join keys, not prediction inputs. Prices, ranks,
other benchmark targets, performance-per-watt/value ratios, submission counts,
and test dates are not features. Manufacturer is a shared categorical feature.
Hardware reference data from Kaggle remains provisional; these experiments do
not turn it into manufacturer-verified specifications.

The RAM dataset does not record host CPU, memory channel layout or full timings.
Its target units have not been independently confirmed, so exported predictions
use `source_native_unverified`, not a fabricated ns or MB/s label. SSD predictions
are Disk Mark points, not sequential MB/s or IOPS.

## Primary protocol

```bash
.venv/bin/python -m Implementation.src.train.transformer_catboost_comparison \
  --output Implementation/results/component_validation_new_run \
  --seeds 42 17 73 --epochs 100 --patience 15
```

A SHA256 hash of seed, component and normalized hardware model assigns 64% train,
16% validation and 20% test (approximately). The same model has the same assignment
in different source datasets. Repeated scenes, versions and storage capacities
for one model stay together. Blender repeats are aggregated by model, exact
software/scene context and OS before fitting.

Records without any numerical hardware evidence are excluded and counted in
`split_report.json`. Completely unseen benchmark contexts in validation/test are
reported separately and excluded from the supported-context metrics. Passing
this test means an unseen model within represented contexts, not arbitrary new
architectures, workloads or operating conditions.

Each task has a context-median baseline, CatBoost and an ordinary one-layer
Transformer (24-dimensional tokens, 4 attention heads). Every numeric feature
also has a missing-value indicator. Numeric statistics and categorical vocabularies
are fit on training data only. Model-specific losses/defaults are used; this is
not an exhaustive or identically tuned model-capacity comparison.

Targets are log-transformed. The Transformer uses SmoothL1 and early stopping
on validation hardware-equal log absolute error. CatBoost uses log-target RMSE
with validation early stopping. Test scores never select checkpoints. Fixed seeds
are replicates, not statistically independent confidence intervals.

## Stronger family/architecture checks

```bash
.venv/bin/python -m Implementation.src.train.transformer_catboost_comparison \
  --prepared-tasks Implementation/results/experiments/validation/component_validation_20261026/prepared_tasks \
  --output Implementation/results/component_family_validation_new_run \
  --protocol family_holdout --seeds 42 \
  --tasks blender_gpu_samples_per_minute blender_cpu_samples_per_minute \
    cpu_passmark_cpuMark cpu_cinebench_r23_singleScore cpu_cinebench_r23_multiScore \
    ram_latency ram_readUncached ram_write storage_ssd_diskmark
```

Predefined held-out sets are Blackwell for GPU, Intel Core 12th-generation models
for CPU, DDR5 for RAM, and Samsung for SSD. These are different types of holdout:
CPU product generation does not prove that every microarchitectural feature is
new, and SSD manufacturer holdout is not a technology-generation test. All
non-held hardware is split into train/validation by the deterministic model hash.
Only contexts represented in training are evaluated.

## Artifacts

Each run writes:

- `dataset_audit.csv`: eligible, feature-only, duplicate, quarantined and out-of-scope sources.
- `prepared_tasks/`: exact modeling tables, feature definitions and limitations.
- `comparison.csv` and `summary.csv`: validation and unknown-hardware test metrics.
- `task/seed_*/transformer.pt`, `encoder.json`, `model_info.json`: trained models.
- `task/seed_*/history.csv`: real epoch losses and validation checkpoint criterion.
- `task/seed_*/split_membership.csv.gz`: auditable group membership.
- `task/seed_*/test_predictions.csv.gz`: measured and predicted held-out results.

MAPE is not accuracy percentage. A mean APE of 30% does not imply "70% accurate".
Compare models within the same target and split. Different benchmark targets,
population difficulty, hardware coverage and missing inputs prevent interpreting
the lowest MAPE across unrelated datasets as the "best dataset".

Metrics include model-equal MAPE, median/P95 APE, context-level rank agreement
(also conditioned on OS when recorded),
and performance-only selection regret. Regret ignores price and compatibility;
it is not a full PC recommendation evaluation. OpenBenchmarking suite units and
directions are not all recorded, so its pooled absolute MAE/R2 have limited meaning
and no selection regret is claimed.

## Inference

Input CSV columns should match `encoder.json`. For RAM, the main numeric inputs
are `capacity_gb` and an explicitly reported `explicit_rate_mt_s`; categorical
inputs are generation and vendor. Constant context fields can be filled from
the saved encoder automatically. Missing numeric inputs retain missing masks.

```bash
.venv/bin/python -m Implementation.src.model.component_transformer_predict \
  --run-dir Implementation/results/experiments/validation/component_validation_20261026/ram_readUncached/seed_42 \
  --input ram_features.csv --output ram_predictions.csv
```

The inference command flags unsupported software contexts, missing numeric
hardware evidence and unseen categories. It does not claim calibrated uncertainty
or guarantee future-architecture accuracy.
