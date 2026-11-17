"""Evaluate an experimental late-fusion CPU/GPU performance index.

This experiment keeps one independent CatBoost model per benchmark.  On the
hardware models that have measurements for every selected benchmark, each
measured and predicted value is divided by the median of that benchmark's
training partition.  The normalized ratios are combined with an equal-weight
geometric mean.

The composite is a newly defined target.  Its error must not be presented as a
replacement for, or a direct improvement to, an individual benchmark model.
The experiment does not modify deployed model bundles or runtime scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr

from Implementation.src.process.catboost_datasets import (
    blender_tasks,
    cpu_specs,
    gpu_specs,
    kaggle_tasks,
)

DEFAULT_SEEDS = (20261026, 20261027, 20261028)
TASKS = {
    "CPU": (
        "cpu_passmark_cpuMark",
        "cpu_passmark_threadMark",
        "cpu_cinebench_r23_singleScore",
        "cpu_cinebench_r23_multiScore",
        "blender_cpu_samples_per_minute",
    ),
    "GPU": (
        "gpu_passmark_G3Dmark",
        "gpu_passmark_G2Dmark",
        "gpu_geekbench_2022",
        "blender_gpu_samples_per_minute",
    ),
}


def partition(component: str, group: str, seed: int) -> str:
    """Assign one hardware model consistently across every benchmark."""

    value = int(
        hashlib.sha256(f"{seed}|{component}|{group}".encode()).hexdigest()[:16],
        16,
    ) / 16**16
    return "train" if value < 0.64 else "validation" if value < 0.80 else "test"


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ape = np.abs(predicted - actual) / actual * 100
    return {
        "MAPE": float(ape.mean()),
        "p95_APE": float(np.percentile(ape, 95)),
        "Spearman": float(spearmanr(actual, predicted).statistic),
    }


def model(seed: int, threads: int) -> CatBoostRegressor:
    """Return the fixed, predeclared model used for every benchmark."""

    return CatBoostRegressor(
        iterations=350,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=seed,
        verbose=False,
        thread_count=threads,
        allow_writing_files=False,
    )


def fit_predict(task, seed: int, threads: int) -> tuple[pd.DataFrame, float]:
    """Fit one benchmark model and return one Test value per hardware model."""

    frame = task.frame.copy()
    frame = frame[frame[task.numeric].notna().any(axis=1)].copy()
    frame["split"] = frame.group.map(
        lambda group: partition(task.component, group, seed)
    )
    for column in task.numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in task.categorical:
        frame[column] = frame[column].fillna("unknown").astype(str)

    train = frame[frame.split.eq("train")]
    validation = frame[frame.split.eq("validation")]
    test = frame[frame.split.eq("test")].copy()
    if min(train.group.nunique(), validation.group.nunique(), test.group.nunique()) < 5:
        raise ValueError(f"Insufficient hardware groups for {task.name}")

    features = [*task.numeric, *task.categorical]
    regressor = model(seed, threads)
    regressor.fit(
        train[features],
        np.log(train.target),
        cat_features=task.categorical,
        eval_set=(validation[features], np.log(validation.target)),
        early_stopping_rounds=35,
        use_best_model=True,
    )
    test["prediction"] = np.exp(
        np.clip(regressor.predict(test[features]), -20, 30)
    )
    # Blender has repeated scenes, versions and operating systems.  The
    # experimental component-level comparison uses one median per hardware.
    grouped = test.groupby("group", as_index=False).agg(
        actual=("target", "median"), predicted=("prediction", "median")
    )
    return grouped, float(train.target.median())


def evaluate_component(tasks, seed: int, threads: int) -> list[dict]:
    outputs = {}
    references = {}
    for task in tasks:
        outputs[task.name], references[task.name] = fit_predict(task, seed, threads)

    common = set.intersection(*(set(frame.group) for frame in outputs.values()))
    if len(common) < 5:
        raise ValueError("Too few common Test hardware models")

    merged = None
    for task in tasks:
        name = task.name
        frame = outputs[name][outputs[name].group.isin(common)].copy()
        frame[f"actual_{name}"] = frame.actual / references[name]
        frame[f"predicted_{name}"] = frame.predicted / references[name]
        frame = frame[["group", f"actual_{name}", f"predicted_{name}"]]
        merged = frame if merged is None else merged.merge(frame, on="group")

    actual_columns = [f"actual_{task.name}" for task in tasks]
    predicted_columns = [f"predicted_{task.name}" for task in tasks]
    actual_composite = (
        np.exp(np.mean(np.log(merged[actual_columns].to_numpy()), axis=1)) * 100
    )
    predicted_composite = (
        np.exp(np.mean(np.log(merged[predicted_columns].to_numpy()), axis=1)) * 100
    )

    component = tasks[0].component
    rows = [
        {
            "seed": seed,
            "component": component,
            "score": "equal_weight_geometric_composite",
            "common_groups": len(common),
            **metrics(actual_composite, predicted_composite),
        }
    ]
    for task in tasks:
        rows.append(
            {
                "seed": seed,
                "component": component,
                "score": task.name,
                "common_groups": len(common),
                **metrics(
                    merged[f"actual_{task.name}"],
                    merged[f"predicted_{task.name}"],
                ),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    cpus = cpu_specs()
    gpus = gpu_specs()
    all_tasks = [*kaggle_tasks(cpus, gpus), *blender_tasks(cpus, gpus)]
    lookup = {task.name: task for task in all_tasks}
    rows = []
    for seed in args.seeds:
        for component, names in TASKS.items():
            selected = [lookup[name] for name in names]
            rows.extend(evaluate_component(selected, seed, args.threads))
            print(f"finished seed={seed} component={component}", flush=True)

    seed_results = pd.DataFrame(rows)
    seed_results.to_csv(args.output / "seed_results.csv", index=False)
    summary = seed_results.groupby(["component", "score"], as_index=False).agg(
        common_groups=("common_groups", "mean"),
        MAPE=("MAPE", "mean"),
        MAPE_sd=("MAPE", "std"),
        p95_APE=("p95_APE", "mean"),
        Spearman=("Spearman", "mean"),
    )
    summary.to_csv(args.output / "summary.csv", index=False)
    (args.output / "run_config.json").write_text(
        json.dumps(
            {
                "status": "EXPERIMENTAL_NOT_DEPLOYED",
                "seeds": args.seeds,
                "split": {"train": 0.64, "validation": 0.16, "test": 0.20},
                "split_unit": "canonical hardware model",
                "tasks": TASKS,
                "normalization": "divide actual and prediction by per-task Train median",
                "aggregation": "equal-weight geometric mean",
                "selection_warning": "No production model, runtime score, or API output is modified by this experiment.",
            },
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
