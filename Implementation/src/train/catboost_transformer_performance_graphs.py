"""Create reproducible dataset and model-performance graphs with pandas.

The graphs summarize already completed held-out-hardware experiments. They do
not retrain models or reinterpret scores from benchmarks with different units.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from Implementation.src.process.catboost_datasets import load_tasks
from Implementation.src.train.training_summary import LABELS

IMPLEMENTATION = Path(__file__).resolve().parents[2]
DEFAULT_VALIDATION = (
    IMPLEMENTATION
    / "results/experiments/validation/component_validation_20261026/summary.csv"
)
DEFAULT_PRODUCTION = (
    IMPLEMENTATION
    / "results/production/catboost_components_20261026/results_by_part.csv"
)
DEFAULT_OUTPUT = IMPLEMENTATION / "results"

COMPONENT_ORDER = {"CPU": 0, "GPU": 1, "RAM": 2, "SSD": 3, "HDD": 4}
MODEL_COLORS = {
    "catboost": "#E07A1F",
    "transformer": "#386CB0",
    "context_median": "#9A9A9A",
}
MODEL_LABELS = {
    "catboost": "CatBoost",
    "transformer": "Transformer",
    "context_median": "Context median",
}


def dataset_overview() -> pd.DataFrame:
    """Describe rows and independent hardware groups for every modeling task."""
    tasks, _ = load_tasks()
    records = []
    for task in tasks:
        target = pd.to_numeric(task.frame["target"], errors="coerce")
        records.append(
            {
                "task": task.name,
                "label": LABELS.get(task.name, task.name),
                "component": task.component,
                "benchmark": task.benchmark,
                "unit": task.unit,
                "rows": len(task.frame),
                "hardware_groups": task.frame["group"].nunique(),
                "contexts": task.frame["context"].nunique(),
                "target_q10": target.quantile(0.10),
                "target_median": target.median(),
                "target_q90": target.quantile(0.90),
            }
        )
    frame = pd.DataFrame(records)
    frame["component_order"] = frame.component.map(COMPONENT_ORDER)
    return frame.sort_values(["component_order", "label"]).drop(
        columns="component_order"
    )


def model_performance(path: Path) -> pd.DataFrame:
    """Select the comparable unknown-hardware test rows from the full summary."""
    frame = pd.read_csv(path)
    required = {
        "task",
        "component",
        "model",
        "partition",
        "MAPE_mean",
        "macro_MAPE_mean",
        "median_APE_mean",
        "p95_APE_mean",
        "Spearman_mean",
        "regret_mean",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Validation summary is missing columns: {sorted(missing)}")
    test = frame[frame.partition.eq("test")].copy()
    test["label"] = test.task.map(LABELS).fillna(test.task)
    test["component_order"] = test.component.map(COMPONENT_ORDER)
    return test.sort_values(["component_order", "label", "model"]).drop(
        columns="component_order"
    )


def _ordered_labels(frame: pd.DataFrame) -> list[str]:
    tasks = frame[["task", "label", "component"]].drop_duplicates()
    tasks["component_order"] = tasks.component.map(COMPONENT_ORDER)
    return tasks.sort_values(["component_order", "label"])["label"].tolist()


def plot_dataset_coverage(frame: pd.DataFrame, output: Path) -> None:
    ordered = frame.set_index("label").loc[_ordered_labels(frame)].copy()
    plot = ordered[["rows", "hardware_groups"]].rename(
        columns={"rows": "Benchmark rows", "hardware_groups": "Hardware groups"}
    )
    ax = plot.plot.barh(
        figsize=(13, 10),
        color=["#A8C4E0", "#245B8A"],
        width=0.78,
    )
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Count (log scale)")
    ax.set_ylabel("")
    ax.set_title(
        "Dataset coverage used by each prediction task\n"
        "Rows may repeat hardware across scenes or contexts"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "dataset_coverage.png", dpi=180)
    plt.close(ax.figure)


def plot_model_mape(frame: pd.DataFrame, output: Path) -> None:
    labels = _ordered_labels(frame)
    pivot = frame.pivot(index="label", columns="model", values="MAPE_mean").reindex(
        labels
    )
    columns = [name for name in MODEL_LABELS if name in pivot]
    plot = pivot[columns].rename(columns=MODEL_LABELS)
    ax = plot.plot.barh(
        figsize=(14, 11),
        color=[MODEL_COLORS[name] for name in columns],
        width=0.82,
    )
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Unknown-hardware test MAPE (%) — lower is better; log scale")
    ax.set_ylabel("")
    ax.set_title(
        "Model error by dataset — identical hardware holdouts within each task\n"
        "Different benchmark units and populations must not be compared as one score"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "unknown_hardware_mape.png", dpi=180)
    plt.close(ax.figure)


def plot_ranking(frame: pd.DataFrame, output: Path) -> None:
    learned = frame[frame.model.isin(["catboost", "transformer"])].copy()
    labels = _ordered_labels(learned)
    pivot = learned.pivot(
        index="label", columns="model", values="Spearman_mean"
    ).reindex(labels)
    columns = [name for name in ("catboost", "transformer") if name in pivot]
    ax = (
        pivot[columns]
        .rename(columns=MODEL_LABELS)
        .plot.barh(
            figsize=(14, 11),
            color=[MODEL_COLORS[name] for name in columns],
            width=0.82,
        )
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-1, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Context-macro Spearman correlation — higher is better")
    ax.set_ylabel("")
    ax.set_title(
        "Ranking quality on unknown hardware by dataset\n"
        "Correlation measures ordering, not absolute score accuracy"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "unknown_hardware_ranking.png", dpi=180)
    plt.close(ax.figure)


def plot_production_catboost(path: Path, output: Path) -> pd.DataFrame:
    frame = pd.read_csv(path).copy()
    required = {"component", "target", "validation_MAPE", "MAPE", "p95_APE"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Production results are missing columns: {sorted(missing)}")
    frame["component_order"] = frame.component.map(COMPONENT_ORDER)
    frame = frame.sort_values(["component_order", "target"])
    plot = frame.set_index("target")[["validation_MAPE", "MAPE", "p95_APE"]].rename(
        columns={
            "validation_MAPE": "Validation MAPE",
            "MAPE": "Test MAPE",
            "p95_APE": "Test p95 error",
        }
    )
    ax = plot.plot.barh(
        figsize=(13, 8),
        color=["#A8C4E0", "#E07A1F", "#B8403A"],
        width=0.82,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Absolute percentage error (%) — lower is better")
    ax.set_ylabel("")
    ax.set_title(
        "Deployed CatBoost targets\n"
        "p95 shows the large-error tail hidden by the average"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "production_catboost_error.png", dpi=180)
    plt.close(ax.figure)
    return frame.drop(columns="component_order")


def best_model_table(frame: pd.DataFrame) -> pd.DataFrame:
    learned = frame[frame.model.isin(["catboost", "transformer"])].copy()
    best_index = learned.groupby("task")["MAPE_mean"].idxmin()
    best = learned.loc[
        best_index,
        ["task", "label", "component", "model", "MAPE_mean", "Spearman_mean"],
    ].copy()
    best = best.rename(
        columns={
            "model": "lowest_MAPE_model",
            "MAPE_mean": "lowest_test_MAPE",
            "Spearman_mean": "selected_model_Spearman",
        }
    )
    values = learned.pivot(index="task", columns="model", values="MAPE_mean")
    best["catboost_test_MAPE"] = best.task.map(values.get("catboost"))
    best["transformer_test_MAPE"] = best.task.map(values.get("transformer"))
    best["absolute_MAPE_difference"] = (
        best.catboost_test_MAPE - best.transformer_test_MAPE
    ).abs()
    best["component_order"] = best.component.map(COMPONENT_ORDER)
    return best.sort_values(["component_order", "label"]).drop(
        columns="component_order"
    )


def write_readme(
    output: Path,
    datasets: pd.DataFrame,
    models: pd.DataFrame,
    production: pd.DataFrame,
) -> None:
    winners = best_model_table(models).lowest_MAPE_model.value_counts()
    rows = "\n".join(
        f"| {row.component} | {row.target} | {row.MAPE:.2f}% | "
        f"{row.p95_APE:.2f}% | {row.Spearman:.3f} |"
        for row in production.itertuples()
    )
    text = f"""# Dataset and model performance graphs

These figures were generated with pandas plotting and Matplotlib from completed
held-out-hardware experiments. They summarize {len(datasets)} prediction tasks.

- `dataset_coverage.png`: row count and independent hardware-group count.
- `unknown_hardware_mape.png`: CatBoost, Transformer and context-median test MAPE.
- `unknown_hardware_ranking.png`: CatBoost and Transformer Spearman ranking quality.
- `production_catboost_error.png`: validation, test and p95 errors for deployed targets.
- `dataset_overview.csv`: dataset size, contexts and target-distribution summary.
- `model_performance.csv`: complete test metrics used by the comparison figures.
- `best_model_by_dataset.csv`: lower-MAPE learned model for each task.
- `production_catboost_performance.csv`: deployed CatBoost metrics.

## Dataset coverage

![Dataset coverage](dataset_coverage.png)

Rows can repeat the same hardware across Blender scenes, operating systems, or
benchmark contexts. `hardware_groups` in `dataset_overview.csv` is the more useful
independence count.

## Unknown-hardware MAPE

![Unknown-hardware MAPE](unknown_hardware_mape.png)

## Unknown-hardware ranking

![Unknown-hardware ranking](unknown_hardware_ranking.png)

## Deployed CatBoost error

![Production CatBoost error](production_catboost_error.png)

| Component | Target | Test MAPE | Test p95 APE | Spearman |
|---|---|---:|---:|---:|
{rows}

Regenerate the committed figures without rebuilding datasets or retraining:

```bash
python -m Implementation.src.train.catboost_transformer_performance_graphs \\
  --use-saved-dataset-overview --use-saved-model-performance
```

CatBoost has the lower test MAPE on {int(winners.get("catboost", 0))} tasks and
Transformer on {int(winners.get("transformer", 0))} tasks. This is not a universal
winner count: every task has a different benchmark, unit, population and evidence
coverage. MAPE is lower-is-better; Spearman is higher-is-better. Dataset row count
is not model accuracy, and p95 should be checked before using an average error.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-summary", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--production-results", type=Path, default=DEFAULT_PRODUCTION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--use-saved-dataset-overview",
        action="store_true",
        help="Reuse output/dataset_overview.csv instead of reading raw datasets.",
    )
    parser.add_argument(
        "--use-saved-model-performance",
        action="store_true",
        help="Reuse output/model_performance.csv instead of the validation summary.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    overview_path = args.output / "dataset_overview.csv"
    if args.use_saved_dataset_overview:
        datasets = pd.read_csv(overview_path)
    else:
        datasets = dataset_overview()
        datasets.to_csv(overview_path, index=False)

    performance_path = args.output / "model_performance.csv"
    if args.use_saved_model_performance:
        models = pd.read_csv(performance_path)
    else:
        models = model_performance(args.validation_summary)
    production = plot_production_catboost(args.production_results, args.output)
    models.to_csv(performance_path, index=False)
    production.to_csv(args.output / "production_catboost_performance.csv", index=False)
    best_model_table(models).to_csv(
        args.output / "best_model_by_dataset.csv", index=False
    )
    plot_dataset_coverage(datasets, args.output)
    plot_model_mape(models, args.output)
    plot_ranking(models, args.output)
    write_readme(args.output, datasets, models, production)
    print(f"Wrote performance report to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
