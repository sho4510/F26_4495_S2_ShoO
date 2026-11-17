# Experimental multi-benchmark late fusion

Status: **experimental, not deployed**.

This experiment asks whether several independently predicted benchmarks for one
component can be combined into a more stable component-level index. It does not
replace any production CatBoost bundle, runtime prediction, workload profile,
or API response.

## Method

One CatBoost model remains independent for each benchmark. Canonical hardware
models are assigned consistently to Train (64%), Validation (16%), and Test
(20%) across every dataset. Only Test hardware with an actual measurement for
every selected benchmark is included in the composite evaluation.

For each benchmark, actual and predicted values are divided by that
benchmark's Train median. The normalized ratios are combined with an
equal-weight geometric mean. For the five CPU benchmarks:

```text
CPU index = 100 * (
    r_blender * r_r23_single * r_r23_multi * r_cpu_mark * r_thread_mark
) ** (1 / 5)
```

The GPU index uses Blender, Geekbench GPU 2022, G2D Mark, and G3D Mark in the
same way. Raw benchmark values are never averaged.

## Three-seed result on the common Test subset

| Component index | Mean common hardware groups | MAPE | p95 APE | Spearman |
|---|---:|---:|---:|---:|
| CPU five-benchmark composite | 24 | 5.31% | 15.21% | 0.943 |
| GPU four-benchmark composite | 29 | 15.24% | 38.86% | 0.976 |

On exactly the same common CPU subset, the lowest individual MAPE was 5.44%
for Cinebench R23 single. The composite was 0.13 percentage points lower, but
its p95 error (15.21%) was higher than R23 single (12.54%), and its Spearman
correlation (0.943) was lower than R23 multi (0.961).

On exactly the same common GPU subset, the lowest individual MAPE was 15.67%
for Geekbench. The composite was 0.43 percentage points lower and had a similar
rank correlation (0.976 versus 0.977).

These are small improvements on small, selected intersections. They may result
partly from error cancellation and do not establish that every individual
benchmark model became more accurate.

## Comparison with current model accuracy

The current three-seed accuracy table in `results/model_performance.csv` uses
each benchmark's full unknown-hardware Test population. The experimental
composite uses only hardware with measurements in all five CPU or all four GPU
datasets. The populations and targets are therefore different.

Examples of the difference are:

| Result | MAPE | Evaluation population |
|---|---:|---|
| Current CPU Blender CatBoost | 47.88% | Full CPU Blender Test population |
| CPU Blender inside this experiment | 10.39% | 24-model common CPU subset |
| Experimental CPU composite | 5.31% | Newly defined composite on the same common subset |
| Current GPU Blender CatBoost | 36.77% | Full GPU Blender Test population |
| GPU Blender inside this experiment | 47.19% | 29-model common GPU subset |
| Experimental GPU composite | 15.24% | Newly defined composite on the same common subset |

The composite values must not be presented as a reduction from 47.88% to 5.31%
or from 36.77% to 15.24%. Such statements would compare different targets and
different hardware populations. `comparison_to_current.csv` records which rows
are directly comparable.

The deployed single-seed CatBoost models are separately documented in
`results/production_catboost_performance.csv`. This experiment compares the
frozen three-seed research protocol and does not replace those deployed models.

## Limitations and promotion requirements

- Only an average of 24 CPU and 29 GPU Test models have all required measured
  benchmarks.
- The equal weights define a research index, not a universal PC-performance
  truth or validated user-workload ratio.
- The composite's low error can reflect cancellation between overprediction
  and underprediction.
- No separate conformal interval has been calibrated for the composite.
- The experiment uses historical aggregate PassMark tables whose exact version
  is not recorded.

Before production use, expand the cross-matched population, freeze a larger
untouched Test set, choose weights without inspecting that Test set, evaluate
recommendation regret, and calibrate a composite-specific prediction interval.

## Reproduction

From the repository root, using an environment containing the project
dependencies:

```bash
python -m Implementation.src.train.multibenchmark_late_fusion \
  --output /tmp/multibenchmark_late_fusion_reproduction
```

Artifacts in this directory:

- `run_config.json`: frozen seeds, split, tasks, normalization, and status.
- `seed_results.csv`: every seed/component/score result.
- `summary.csv`: three-seed means and standard deviations.
- `comparison_to_current.csv`: common-subset results beside the current frozen
  model table, with a direct-comparability flag.
