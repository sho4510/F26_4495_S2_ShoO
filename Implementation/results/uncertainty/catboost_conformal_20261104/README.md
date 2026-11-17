# CatBoost 90% prediction-interval experiment

This experiment retrained the ten deployed component targets with five
deterministic random seeds. Every seed assigned canonical hardware groups to
three disjoint partitions:

- 64% Train: model fitting only;
- 16% Calibration: finite-sample 90% interval quantile only;
- 20% Test: final coverage measurement only.

The fixed production hyperparameters and tree counts were reused. Calibration
and Test labels were never used for model fitting. The nonconformity score is
the absolute log error:

```text
score = abs(log(measured) - log(predicted))
lower = predicted / exp(q90)
upper = predicted * exp(q90)
```

## Results across five seeds

The factors below are medians across seeds. Multiply a prediction by the lower
and upper factors to obtain its plausible range. Coverage columns show the mean
Test coverage, followed by the minimum and maximum seed coverage.

| Metric | Row interval factors | Row Test coverage | All-context hardware factors | Hardware Test coverage |
|---|---:|---:|---:|---:|
| CPU Blender render | 0.542–1.844 | 90.5% (87.5–92.4%) | 0.170–5.884 | 89.8% (87.4–91.1%) |
| GPU Blender render | 0.508–1.969 | 88.8% (84.3–93.0%) | 0.112–8.936 | 88.3% (77.8–97.2%) |
| CPU Cinebench multi | 0.740–1.351 | 92.6% (84.4–95.9%) | 0.740–1.351 | 92.6% (84.4–95.9%) |
| CPU Cinebench single | 0.866–1.155 | 89.7% (75.6–98.1%) | 0.866–1.155 | 89.7% (75.6–98.1%) |
| GPU Geekbench compute | 0.638–1.568 | 93.0% (90.6–95.2%) | 0.577–1.733 | 90.9% (89.5–92.9%) |
| RAM latency | 0.616–1.624 | 89.8% (89.0–90.5%) | 0.616–1.624 | 89.8% (89.0–90.5%) |
| RAM read | 0.675–1.483 | 89.5% (88.5–90.4%) | 0.675–1.483 | 89.5% (88.5–90.4%) |
| RAM write | 0.648–1.544 | 89.9% (88.5–91.2%) | 0.648–1.544 | 89.8% (88.5–91.2%) |
| SSD Disk Mark | 0.375–2.669 | 90.0% (88.4–91.4%) | 0.368–2.719 | 89.7% (88.9–91.5%) |
| HDD Disk Mark | 0.624–1.602 | 89.6% (86.4–92.5%) | 0.617–1.621 | 89.9% (87.0–93.4%) |

The row interval describes one retained benchmark context. Because multiple
contexts can belong to the same hardware, it is exploratory rather than an
independence-based guarantee. The all-context interval calibrates the maximum
error per hardware group and is the more conservative hardware-level result.

CPU single-thread and GPU Blender use relatively few Calibration groups and
show high seed variance. The very wide Blender all-context intervals are not
useful for a production recommendation score yet. A reported mean close to 90%
does not mean every random split achieved 90% coverage.

Files:

- `run_config.json`: split and interpretation policy;
- `seed_results.csv`: one result per target and seed;
- `summary.csv`: five-seed aggregate;
- `<task>/seed_<seed>/interval.json`: exact interval and coverage;
- calibration/Test predictions and split membership for audit.

Reproduce from the repository root:

```bash
.venv/bin/python -m Implementation.src.train.catboost_conformal \
  --output Implementation/results/uncertainty/catboost_conformal_REPRODUCED
```
