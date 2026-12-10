# Evaluation results

These files describe different benchmark targets and experiments. A predicted
score is not a measured universal PC performance score. Compare models only on
the same target and compatible test split; lower MAPE indicates lower average
absolute percentage error on that test set.

## Production models

[`production_catboost_performance.csv`](production_catboost_performance.csv)
and [`production_catboost_error.png`](production_catboost_error.png) describe
the deployed CatBoost release. For example, its held-out test MAPE is 9.52%
for Cinebench R23 multi, 60.85% for Blender GPU rendering, and 46.83% for SSD
Disk Mark. These use different hardware and targets, so the numbers are not a
single leaderboard or a guarantee for a new device. See the
[model README](../src/model/README.md) for the full table and interpretation.

## CatBoost and Transformer comparison

[`model_performance.csv`](model_performance.csv) contains the historical
three-seed hardware-holdout comparison, while
[`unknown_hardware_mape.png`](unknown_hardware_mape.png) and
[`unknown_hardware_ranking.png`](unknown_hardware_ranking.png) visualize error
and rank agreement. These results do not measure the exact production model
release. `best_model_by_dataset.csv` is a comparison summary; it does not mean
the production application dynamically selects a model per task.

## Dataset coverage and research

[`dataset_overview.csv`](dataset_overview.csv) and
[`dataset_coverage.png`](dataset_coverage.png) show row and hardware-group
coverage. Rows can repeat hardware under different benchmark conditions, so
they are not independent devices. The
[multi-benchmark late-fusion experiment](experiments/multibenchmark_late_fusion/README.md)
is research only and is not the deployed score. Its selected test population
differs from the full-population production evaluation. RAM source units remain
unverified for the marked targets.

Prediction intervals in the application are experimental; no demonstrated
90% coverage for the combined whole-build recommendation is claimed.
