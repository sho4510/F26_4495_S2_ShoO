# Component and total scoring

`component_scoring.py` converts benchmark predictions with different units into
comparable relative indices, calculates component scores, and calculates one
workload-specific total score.

The scorer does not train a model. CatBoost predicts native benchmark values;
the scorer converts and combines those predictions.

## Scoring flow

```text
Raw benchmark prediction
  -> compare with a fixed reference under the same benchmark conditions
  -> metric score where reference = 100
  -> component score using PARTS ratios
  -> workload total using PROFILES ratios
  -> apply compatibility and capacity gates
```

## Step 1: Normalize every metric

For a metric where a higher value is better:

```text
metric score = 100 × predicted value / reference value
```

For latency, where a lower value is better:

```text
metric score = 100 × reference latency / predicted latency
```

Therefore:

- `100` means equal to the fixed reference.
- `150` means 50% better than the reference for that benchmark.
- `80` means 20% below the reference for that benchmark.

Only values measured or predicted under matching benchmark conditions may be
compared. Raw Cinebench, Blender, Geekbench, RAM, and Disk Mark values are never
added directly because their units and scales are different.

## Step 2: Component-score ratios

The `PARTS` mapping defines how normalized metrics are combined within each
component score.

| Component score | Metrics and ratios | Meaning |
|---|---|---|
| `CPU` | 30% `cpu_single` + 70% `cpu_multi` | General CPU compute, emphasizing parallel work while retaining single-thread performance |
| `CPU_render` | 100% `cpu_render` | CPU Blender Cycles rendering only |
| `GPU_compute` | 100% `gpu_compute` | Geekbench GPU compute only |
| `GPU_render` | 100% `gpu_render` | GPU Blender Cycles rendering only |
| `RAM` | 40% `ram_read` + 40% `ram_write` + 20% `ram_latency` | Balanced memory throughput with a smaller latency contribution |
| `RAM_with_ramspeed_experimental` | 30% `ram_read` + 30% `ram_write` + 15% `ram_latency` + 25% `ram_ramspeed_experimental` | Future experimental RAM score; unavailable until a RAMspeed production model is deployed |
| `SSD` | 100% `ssd_diskmark` | SSD Disk Mark only |
| `HDD` | 100% `hdd_diskmark` | HDD Disk Mark only |

These ratios are explicit design preferences, not ratios learned from user
application traces. The CPU `30/70` split assumes a compute-oriented workload
where multi-thread performance matters more. The RAM `40/40/20` split treats
read and write throughput equally and gives latency a smaller contribution.
Different real applications may require different ratios.

The deployed RAM score is the extended proposal renormalized over the three
currently deployed signals: `30:30:15` becomes `40:40:20` after excluding the
unavailable RAMspeed 25%. This definition is fixed. The scorer does not silently
renormalize weights when a request is missing an expected metric.

## Step 3: Total-score profiles

The `PROFILES` mapping defines which normalized metrics contribute to the total
score for a selected use case.

| Profile | Total-score ratios | Intended interpretation |
|---|---|---|
| `balanced_compute` | 15% CPU single + 35% CPU multi + 50% GPU compute | CPU contributes 50% in total and GPU compute contributes 50% |
| `cpu_compute` | 30% CPU single + 70% CPU multi | CPU-oriented processing |
| `cpu_render` | 100% CPU render | Blender CPU rendering for the selected conditions |
| `gpu_render` | 100% GPU render | Blender GPU rendering for the selected conditions |
| `full_components_experimental` | 6% CPU single + 14% CPU multi + 50% GPU compute + 6% RAM read + 6% RAM write + 3% RAM latency + 15% SSD | Experimental GPU-heavy whole-build recommendation index |

The experimental full profile can also be grouped as:

```text
CPU compute  = 20%
GPU compute  = 50%
RAM          = 15%
SSD          = 15%
Total        = 100%
```

HDD, CPU rendering, and GPU rendering are not included in that profile. They
remain available as separate component or workload scores. Mixing rendering
metrics into a general compute profile would silently assume that every user
runs Blender, which is not justified.

## Why use a geometric mean?

The scorer combines positive relative indices with a weighted geometric mean:

```text
total = 100 × product((metric score / 100) ^ weight)
```

This is used instead of a simple sum because all inputs are ratios relative to a
common reference. It keeps the reference build at `100`, is scale-consistent,
and prevents one very high component from completely compensating for a very
weak required component.

For example, two equally weighted scores of `200` and `50` produce:

```text
Arithmetic mean = 125
Geometric mean  = 100
```

The geometric result shows that doubling one required capability does not erase
halving another required capability. This aggregation method does not make the
prediction model generalize to unknown hardware; model generalization and score
aggregation are separate issues.

## Equal-weight sensitivity check

Workload relevance defines the primary score. Model MAPE does not define the
workload weights; prediction quality is represented by uncertainty intervals.
For transparency, every successful evaluation also returns
`equal_weight_sensitivity_score`, calculated over exactly the same required
metrics with equal weights. A large difference between the primary and
equal-weight results means the recommendation is sensitive to the selected
profile. It does not replace the primary score, and missing metrics are never
silently ignored.

## Component score versus total score

`component_scores` reports all component scores that can be calculated from the
available predictions. `total_performance_score` uses only metrics selected by
the current workload profile.

For example, SSD performance can appear under `component_scores.SSD` while not
affecting the `balanced_compute` total. This is intentional: that profile uses
only CPU and GPU compute.

## Experimental 90% intervals

Each deployed CatBoost task can return a lower and upper plausible prediction
from its model-matched `uncertainty.json`. The scorer converts both endpoints to
relative metric scores. For latency it reverses the endpoints because lower raw
latency is better. It then applies the same component ratios and weighted
geometric mean to create:

- `metric_score_intervals_90`;
- `component_score_intervals_90`;
- `total_performance_interval_90`; and
- their wider `conservative_*` equivalents.

These ranges are retrospective split-conformal diagnostics. They describe the
error distribution in the stored hardware-group Calibration/Audit split and do
not guarantee 90% coverage after a distribution shift or for a completely new
architecture. For a risk-aware EA, keep point performance and uncertainty as
separate objectives, or optimize the conservative lower bound after confirming
that the chosen workload treats every metric as beneficial.

## When the total score is unavailable

The API returns `total_performance_score: null` when any required condition is
not satisfied:

- a weighted prediction required by the selected profile is missing;
- a socket, memory, PCIe, case-fit, PSU, or cooling check is false or unknown;
- available RAM, VRAM, or storage is missing or below the requirement;
- predictions use inconsistent reference sets; or
- a prediction has an unsupported status or mismatched benchmark context.

Inspect `status`, `missing_weighted_metrics`, `failed_constraints`,
`unverified_constraints`, and `metric_errors` to find the cause.

## Use with an evolutionary algorithm

Choose and freeze the workload profile before running the evolutionary
algorithm. The algorithm should optimize build choices, not alter the scoring
weights to make its own candidates look better.

When requirements are not known in advance, prefer separate objectives such as
performance, price, power, and prediction uncertainty instead of pretending one
fixed total score is universal. The current ratios are reasonable experimental
defaults for the named profiles, but they are not an empirical definition of
all PC performance.
