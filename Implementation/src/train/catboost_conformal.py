"""Calibrate hardware-holdout prediction intervals across several random seeds.

This experiment uses exactly three disjoint partitions for every seed:

* train: fit one fixed CatBoost configuration;
* calibration: estimate a finite-sample 90% log-residual quantile;
* test: measure interval coverage once, without changing the interval.

Canonical hardware groups, rather than rows, are assigned to partitions.  Two
intervals are reported: an exploratory row interval and a conservative interval
whose calibration score is the maximum error observed for each hardware group.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool

from Implementation.src.process.catboost_datasets import Task
from Implementation.src.train.catboost_train import (
    SELECTION,
    feature_frame,
    hardware_weights,
    make_model,
    predictions,
    write_json,
)
from Implementation.src.train.transformer_catboost_comparison import (
    FeatureEncoder,
    split_task,
)

DEFAULT_PREPARED = Path(
    "Implementation/results/experiments/validation/"
    "component_validation_20261026/prepared_tasks"
)
DEFAULT_CONFIGS = Path("Implementation/src/model/weights/catboost_components")
EXPERIMENTAL_METRICS = {
    "ram_openbenchmarking_ramspeed_2021": "ram_ramspeed_experimental",
    "ram_openbenchmarking_stream_2021": "ram_stream_experimental",
}


def finite_sample_quantile(scores: np.ndarray, confidence: float) -> float:
    """Return the split-conformal order statistic without interpolation."""

    values = np.sort(np.asarray(scores, dtype=float))
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("calibration scores must be finite and non-empty")
    rank = min(len(values), math.ceil((len(values) + 1) * confidence))
    return float(values[rank - 1])


def log_errors(frame: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    output = frame[["group", "context"]].copy()
    output["target"] = frame.target.to_numpy(float)
    output["prediction"] = np.asarray(predicted, dtype=float)
    output["abs_log_error"] = np.abs(
        np.log(output.target.to_numpy()) - np.log(output.prediction.to_numpy())
    )
    return output


def coverage(scores: np.ndarray, quantile: float) -> float:
    return float(np.mean(np.asarray(scores, dtype=float) <= quantile))


def load_fixed_configuration(root: Path, task_name: str) -> tuple[dict, int, str]:
    path = root / task_name / "production" / "selection.json"
    if not path.exists():
        return (
            {"depth": 6, "l2_leaf_reg": 10, "learning_rate": 0.05},
            400,
            "fixed_experimental_default",
        )
    value = json.loads(path.read_text())
    return value["selected"], int(value["selected_tree_count"]), str(path)


def calibrate_one(
    task: Task,
    seed: int,
    confidence: float,
    settings_root: Path,
    output: Path,
    threads: int,
) -> dict:
    directory = output / task.name / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    splits, split_report = split_task(task, seed)
    splits["calibration"] = splits.pop("validation")
    split_report["counts"]["calibration"] = split_report["counts"].pop("validation")
    split_report["partition_roles"] = {
        "train": "model fitting only",
        "calibration": "interval quantile only",
        "test": "final coverage evaluation only",
    }
    write_json(directory / "split_report.json", split_report)

    memberships = []
    for part in ("train", "calibration", "test"):
        rows = splits[part][["group", "context"]].copy()
        rows["split"] = part
        memberships.append(rows)
    pd.concat(memberships).drop_duplicates().to_csv(
        directory / "split_membership.csv.gz", index=False
    )

    encoder = FeatureEncoder().fit(splits["train"], task.numeric, task.categorical)
    encoded = {
        part: feature_frame(encoder, rows)
        for part, rows in splits.items()
        if part in {"train", "calibration", "test"}
    }
    settings, trees, configuration_source = load_fixed_configuration(
        settings_root, task.name
    )
    model = make_model(settings, seed, trees, threads)
    model.fit(
        Pool(
            encoded["train"],
            np.log(splits["train"].target),
            cat_features=task.categorical,
            weight=hardware_weights(splits["train"]),
        )
    )
    calibration = log_errors(
        splits["calibration"], predictions(model, encoded["calibration"])
    )
    test = log_errors(splits["test"], predictions(model, encoded["test"]))

    # Row scores describe one benchmark context. Repeated contexts from the same
    # hardware are dependent, so this interval is labeled exploratory.
    row_q = finite_sample_quantile(calibration.abs_log_error, confidence)
    # Hardware-group maxima make the exchangeable unit the hardware model and
    # ask whether every retained context for that model is covered.
    calibration_group_max = calibration.groupby("group").abs_log_error.max()
    test_group_max = test.groupby("group").abs_log_error.max()
    group_q = finite_sample_quantile(calibration_group_max, confidence)

    for name, quantile in (("row", row_q), ("hardware_all_contexts", group_q)):
        factor = math.exp(quantile)
        test[f"{name}_lower"] = test.prediction / factor
        test[f"{name}_upper"] = test.prediction * factor
    calibration.to_csv(directory / "calibration_predictions.csv.gz", index=False)
    test.to_csv(directory / "test_predictions.csv.gz", index=False)

    result = {
        "task": task.name,
        "metric": SELECTION.get(
            task.name, (EXPERIMENTAL_METRICS.get(task.name, task.name), "")
        )[0],
        "component": task.component,
        "seed": seed,
        "confidence": confidence,
        "train_groups": int(splits["train"].group.nunique()),
        "calibration_groups": int(splits["calibration"].group.nunique()),
        "test_groups": int(splits["test"].group.nunique()),
        "row_q_abs_log": row_q,
        "row_lower_factor": math.exp(-row_q),
        "row_upper_factor": math.exp(row_q),
        "row_test_coverage": coverage(test.abs_log_error, row_q),
        "group_max_q_abs_log": group_q,
        "group_lower_factor": math.exp(-group_q),
        "group_upper_factor": math.exp(group_q),
        "group_all_contexts_test_coverage": coverage(test_group_max, group_q),
        "test_MAPE_percent": float(
            (
                np.abs(test.prediction.to_numpy() - test.target.to_numpy())
                / test.target.to_numpy()
            ).mean()
            * 100
        ),
        "settings": settings,
        "trees": trees,
        "configuration_source": configuration_source,
    }
    write_json(directory / "interval.json", result)
    return result


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["task", "metric", "component"], as_index=False).agg(
        seeds=("seed", "nunique"),
        calibration_groups_min=("calibration_groups", "min"),
        test_groups_min=("test_groups", "min"),
        test_MAPE_mean=("test_MAPE_percent", "mean"),
        test_MAPE_min=("test_MAPE_percent", "min"),
        test_MAPE_max=("test_MAPE_percent", "max"),
        row_lower_factor_median=("row_lower_factor", "median"),
        row_upper_factor_median=("row_upper_factor", "median"),
        row_coverage_mean=("row_test_coverage", "mean"),
        row_coverage_min=("row_test_coverage", "min"),
        row_coverage_max=("row_test_coverage", "max"),
        group_lower_factor_median=("group_lower_factor", "median"),
        group_upper_factor_median=("group_upper_factor", "median"),
        group_coverage_mean=("group_all_contexts_test_coverage", "mean"),
        group_coverage_min=("group_all_contexts_test_coverage", "min"),
        group_coverage_max=("group_all_contexts_test_coverage", "max"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--settings-root", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[20261104, 20261105, 20261106, 20261107, 20261108]
    )
    parser.add_argument("--confidence", type=float, default=0.90)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tasks", nargs="*")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    descriptors = json.loads((args.prepared / "task_descriptors.json").read_text())
    eligible = set(SELECTION) | set(EXPERIMENTAL_METRICS)
    selected = [
        descriptor
        for descriptor in descriptors
        if descriptor["name"] in eligible
        and (not args.tasks or descriptor["name"] in args.tasks)
    ]
    write_json(
        args.output / "run_config.json",
        {
            "confidence": args.confidence,
            "seeds": args.seeds,
            "partition_ratio": {"train": 0.64, "calibration": 0.16, "test": 0.20},
            "partition_unit": "canonical hardware group",
            "model_selection": "Fixed predeclared hyperparameters and tree counts; production settings are reused when available, otherwise the recorded experimental default is used. No calibration or test labels are used for fitting.",
            "interpretation": {
                "row": "Exploratory interval for one context; rows can be dependent within hardware.",
                "hardware_all_contexts": "Conservative group-max interval covering every retained context of a hardware model.",
            },
        },
    )
    results = []
    for descriptor in selected:
        task = Task(
            **{
                **descriptor,
                "frame": pd.read_csv(args.prepared / f"{descriptor['name']}.csv.gz"),
            }
        ).clean()
        for seed in args.seeds:
            result = calibrate_one(
                task,
                seed,
                args.confidence,
                args.settings_root,
                args.output,
                args.threads,
            )
            results.append(result)
            pd.DataFrame(results).to_csv(args.output / "seed_results.csv", index=False)
            print(
                f"DONE {task.name} seed={seed} "
                f"row={result['row_test_coverage']:.3f} "
                f"group={result['group_all_contexts_test_coverage']:.3f}",
                flush=True,
            )
    summary = summarize(pd.DataFrame(results))
    summary.to_csv(args.output / "summary.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
