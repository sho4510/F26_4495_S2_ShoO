# Dataset and model performance graphs

These figures were generated with pandas plotting and Matplotlib from completed
held-out-hardware experiments. They summarize 19 prediction tasks.

- `dataset_coverage.png`: row count and independent hardware-group count.
- `unknown_hardware_mape.png`: CatBoost, Transformer and context-median test MAPE.
- `unknown_hardware_ranking.png`: CatBoost and Transformer Spearman ranking quality.
- `production_catboost_error.png`: validation, test and p95 errors for deployed targets.
- `dataset_overview.csv`: dataset size, contexts and target-distribution summary.
- `model_performance.csv`: complete test metrics used by the comparison figures.
- `best_model_by_dataset.csv`: lower-MAPE learned model for each task.
- `production_catboost_performance.csv`: deployed CatBoost metrics.

Regenerate the committed figures without rebuilding datasets or retraining:

```bash
python -m Implementation.src.train.catboost_transformer_performance_graphs \
  --use-saved-dataset-overview --use-saved-model-performance
```

CatBoost has the lower test MAPE on 14 tasks and
Transformer on 5 tasks. This is not a universal
winner count: every task has a different benchmark, unit, population and evidence
coverage. MAPE is lower-is-better; Spearman is higher-is-better. Dataset row count
is not model accuracy, and p95 should be checked before using an average error.
