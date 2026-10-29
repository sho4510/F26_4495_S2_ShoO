"""Train selected component targets; choose settings on validation hardware only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from Implementation.src.process.catboost_datasets import Task
from Implementation.src.train.transformer_catboost_comparison import (
    FeatureEncoder,
    metrics,
    split_task,
)

DEFAULT_PREPARED = Path(
    "Implementation/results/experiments/validation/"
    "component_validation_20261026/prepared_tasks"
)
SELECTION = {
    "cpu_cinebench_r23_singleScore": (
        "cpu_single",
        "Versioned R23 single-thread target; small but consistent hardware table.",
    ),
    "cpu_cinebench_r23_multiScore": (
        "cpu_multi",
        "Versioned R23 multi-thread target; do not substitute for every CPU workload.",
    ),
    "blender_cpu_samples_per_minute": (
        "cpu_render",
        "Direct CPU Cycles target; retain exact scene/software/OS conditions despite higher errors.",
    ),
    "blender_gpu_samples_per_minute": (
        "gpu_render",
        "Direct GPU Cycles target; legacy seconds are a separate older workload, not a lower-error replacement.",
    ),
    "gpu_geekbench_2022": (
        "gpu_compute",
        "Older snapshot identified as Geekbench 5; the 2024 snapshot's major version is unverified.",
    ),
    "ram_latency": (
        "ram_latency",
        "Only available memory target; host platform/timings and native unit remain unverified.",
    ),
    "ram_readUncached": (
        "ram_read",
        "Only available memory target; experimental, not universal memory bandwidth.",
    ),
    "ram_write": (
        "ram_write",
        "Only available memory target; experimental and platform-confounded.",
    ),
    "storage_ssd_diskmark": (
        "ssd_diskmark",
        "Available SSD Disk Mark target; controller/NAND/interface facts are sparse.",
    ),
    "storage_hdd_diskmark": (
        "hdd_diskmark",
        "HDD evaluated separately from SSD; optional storage target.",
    ),
}
CANDIDATES = [
    {"depth": 4, "l2_leaf_reg": 10, "learning_rate": 0.05},
    {"depth": 6, "l2_leaf_reg": 3, "learning_rate": 0.05},
    {"depth": 8, "l2_leaf_reg": 10, "learning_rate": 0.05},
]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def load_encoder(saved: dict) -> FeatureEncoder:
    encoder = FeatureEncoder()
    for key, value in saved.items():
        setattr(encoder, key, value)
    return encoder


def feature_frame(encoder: FeatureEncoder, frame: pd.DataFrame) -> pd.DataFrame:
    numbers, _ = encoder.transform(frame)
    names = [
        part for c in encoder.numeric for part in (f"{c}_log_scaled", f"{c}_missing")
    ]
    output = pd.DataFrame(numbers, columns=names)
    for col in encoder.categorical:
        output[col] = frame[col].astype(str).to_numpy()
    return output


def hardware_weights(frame: pd.DataFrame) -> np.ndarray:
    weights = 1 / frame.groupby("group").group.transform("size").to_numpy(float)
    return weights / weights.mean()


def selection_error(frame: pd.DataFrame, predicted: np.ndarray) -> float:
    error = np.abs(np.log(predicted) - np.log(frame.target.to_numpy(float)))
    return float(
        pd.DataFrame({"group": frame.group.to_numpy(), "error": error})
        .groupby("group")
        .error.mean()
        .mean()
    )


def make_model(
    settings: dict, seed: int, iterations: int, threads: int
) -> CatBoostRegressor:
    return CatBoostRegressor(
        **settings,
        iterations=iterations,
        loss_function="RMSE",
        random_seed=seed,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )


def predictions(model: CatBoostRegressor, features: pd.DataFrame) -> np.ndarray:
    return np.exp(np.clip(model.predict(features), -20, 30))


def reference_table(frame: pd.DataFrame) -> tuple[list[str], list[dict]]:
    conditions = ["context", *(["os"] if "os" in frame else [])]
    grouped = frame.groupby([*conditions, "group"], as_index=False).target.median()
    reference = grouped.groupby(conditions, as_index=False).target.median()
    return conditions, reference.rename(columns={"target": "reference"}).to_dict(
        "records"
    )


def train_one(
    task: Task, seed: int, output: Path, iterations: int, threads: int
) -> list[dict]:
    started = time.monotonic()
    directory = output / task.name / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    splits, split_report = split_task(task, seed)
    write_json(directory / "split_report.json", split_report)
    pd.concat(
        [f[["group", "context", "split"]] for f in splits.values()]
    ).drop_duplicates().to_csv(directory / "split_membership.csv.gz", index=False)
    encoder = FeatureEncoder().fit(splits["train"], task.numeric, task.categorical)
    write_json(directory / "selection_encoder.json", encoder.to_json())
    encoded = {part: feature_frame(encoder, rows) for part, rows in splits.items()}
    pools = {
        part: Pool(
            encoded[part],
            np.log(rows.target),
            cat_features=task.categorical,
            weight=hardware_weights(rows),
        )
        for part, rows in splits.items()
        if part != "test"
    }
    trials = []
    best_model, best_score, best_settings = None, float("inf"), None
    for index, settings in enumerate(CANDIDATES):
        model = make_model(settings, seed, iterations, threads)
        model.fit(
            pools["train"],
            eval_set=pools["validation"],
            early_stopping_rounds=50,
            use_best_model=True,
        )
        predicted = predictions(model, encoded["validation"])
        score = selection_error(splits["validation"], predicted)
        trials.append(
            {
                "candidate": index,
                **settings,
                "trees": model.tree_count_,
                "validation_macro_log_mae": score,
            }
        )
        write_json(
            directory / f"candidate_{index}_history.json", model.get_evals_result()
        )
        if score < best_score:
            best_model, best_score, best_settings = model, score, settings
    assert best_model is not None
    write_json(
        directory / "selection.json",
        {
            "criterion": "validation hardware-equal log MAE",
            "trials": trials,
            "selected": best_settings,
            "selected_tree_count": best_model.tree_count_,
            "test_used_for_selection": False,
        },
    )
    best_model.save_model(str(directory / "validation_selected.cbm"))
    validation_scores = metrics(
        splits["validation"],
        predictions(best_model, encoded["validation"]),
        task.higher_is_better,
    )

    # Freeze configuration and tree count, then refit without ever using test labels.
    fitted = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    final_encoder = FeatureEncoder().fit(fitted, task.numeric, task.categorical)
    final_features = feature_frame(final_encoder, fitted)
    final = make_model(best_settings, seed, best_model.tree_count_, threads)
    final.fit(
        Pool(
            final_features,
            np.log(fitted.target),
            cat_features=task.categorical,
            weight=hardware_weights(fitted),
        )
    )
    final.save_model(str(directory / "catboost.cbm"))
    write_json(directory / "encoder.json", final_encoder.to_json())
    test_features = feature_frame(final_encoder, splits["test"])
    predicted = predictions(final, test_features)
    test_scores = metrics(splits["test"], predicted, task.higher_is_better)
    columns = ["group", "context", "target", *(["os"] if "os" in task.frame else [])]
    for part, values in (
        ("validation", predictions(best_model, encoded["validation"])),
        ("test", predicted),
    ):
        table = splits[part][columns].copy()
        table["catboost"] = values
        table.to_csv(directory / f"{part}_predictions.csv.gz", index=False)
    conditions, references = reference_table(fitted)
    write_json(
        directory / "references.json",
        {
            "conditions": conditions,
            "rows": references,
            "definition": "Fixed model-equal median from train+validation only; no test targets.",
        },
    )
    ranges = {
        c: {"min": float(fitted[c].min()), "max": float(fitted[c].max())}
        for c in final_encoder.numeric
    }
    write_json(
        directory / "model_info.json",
        {
            "task": task.name,
            "metric": SELECTION[task.name][0],
            "component": task.component,
            "benchmark": task.benchmark,
            "unit": task.unit,
            "higher_is_better": task.higher_is_better,
            "seed": seed,
            "trees": final.tree_count_,
            "settings": best_settings,
            "fitted_partitions": ["train", "validation"],
            "test_used_for_selection": False,
            "validation_from_train_only_model": True,
            "numeric_ranges": ranges,
            "notes": task.notes,
            "seconds": time.monotonic() - started,
            "feature_names": final.feature_names_,
        },
    )
    pd.DataFrame(
        {"feature": final.feature_names_, "importance": final.feature_importances_}
    ).sort_values("importance", ascending=False).to_csv(
        directory / "feature_importance.csv", index=False
    )
    write_json(
        directory / "metrics.json",
        {"validation": validation_scores, "test": test_scores},
    )
    print(
        f"DONE {task.name} seed={seed} trees={final.tree_count_} validation_MAPE={validation_scores['MAPE_percent']:.2f} test_MAPE={test_scores['MAPE_percent']:.2f}",
        flush=True,
    )
    return [
        {
            "task": task.name,
            "metric": SELECTION[task.name][0],
            "component": task.component,
            "seed": seed,
            "partition": part,
            **score,
        }
        for part, score in (("validation", validation_scores), ("test", test_scores))
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[20261026, 20261027, 20261028]
    )
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tasks", nargs="*")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    descriptors = json.loads((args.prepared / "task_descriptors.json").read_text())
    selected = [
        d
        for d in descriptors
        if d["name"] in SELECTION and (not args.tasks or d["name"] in args.tasks)
    ]
    sources = {
        d["name"]: hashlib.sha256(
            (args.prepared / f"{d['name']}.csv.gz").read_bytes()
        ).hexdigest()
        for d in selected
    }
    write_json(
        args.output / "run_config.json",
        {
            "seeds": args.seeds,
            "candidates": CANDIDATES,
            "max_iterations": args.iterations,
            "threads": args.threads,
            "prepared": str(args.prepared.resolve()),
            "source_sha256": sources,
            "selection": {
                d["name"]: {
                    "metric": SELECTION[d["name"]][0],
                    "reason": SELECTION[d["name"]][1],
                }
                for d in selected
            },
            "split_policy": "Existing canonical-model SHA256 64/16/20, fresh seeds fixed before any new test evaluation; three overlapping replicates, not independent confidence intervals.",
            "development_limit": "Dataset/feature design uses previously inspected data. Fresh group splits are not a prospective new-architecture or temporal test.",
        },
    )
    results = []
    for desc in selected:
        task = Task(
            **{**desc, "frame": pd.read_csv(args.prepared / f"{desc['name']}.csv.gz")}
        ).clean()
        for seed in args.seeds:
            results.extend(
                train_one(task, seed, args.output, args.iterations, args.threads)
            )
            pd.DataFrame(results).to_csv(args.output / "comparison.csv", index=False)
    frame = pd.DataFrame(results)
    summary = frame.groupby(
        ["task", "metric", "component", "partition"], as_index=False
    ).agg(
        seeds=("seed", "nunique"),
        MAPE=("MAPE_percent", "mean"),
        macro_MAPE=("macro_group_MAPE_percent", "mean"),
        median_APE=("median_APE_percent", "mean"),
        p95_APE=("p95_APE_percent", "mean"),
        Spearman=("context_macro_Spearman", "mean"),
        regret=("selection_regret_percent", "mean"),
        models_min=("groups", "min"),
        models_max=("groups", "max"),
    )
    summary.to_csv(args.output / "summary.csv", index=False)
    print(
        f"Finished {len(results) // 2} saved CatBoost models: {args.output}", flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
