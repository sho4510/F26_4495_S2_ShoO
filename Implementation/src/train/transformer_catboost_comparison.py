"""Train offline Transformers and baselines with deterministic hardware holdouts.

Usage: python -m Implementation.src.train.transformer_catboost_comparison --output PATH
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostError, CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from torch import nn

from Implementation.src.model.component_transformer_model import (
    ModelConfig,
    PerformanceModel,
)
from Implementation.src.process.catboost_datasets import (
    Task,
    audit_sources,
    load_tasks,
)


class FeatureEncoder:
    def fit(
        self, frame: pd.DataFrame, numeric: list[str], categorical: list[str]
    ) -> FeatureEncoder:
        self.numeric = [c for c in numeric if frame[c].notna().any()]
        self.categorical = list(categorical)
        self.statistics = {}
        self.vocab = {}
        for name in self.numeric:
            raw = pd.to_numeric(frame[name], errors="coerce").to_numpy(float)
            values = np.log1p(raw[np.isfinite(raw)].clip(min=0))
            self.statistics[name] = {
                "median": float(np.median(values)),
                "mean": float(values.mean()),
                "std": max(float(values.std()), 1e-5),
            }
        for name in self.categorical:
            self.vocab[name] = {
                v: i + 1 for i, v in enumerate(sorted(frame[name].astype(str).unique()))
            }
        return self

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        columns = []
        for name in self.numeric:
            raw = pd.to_numeric(frame[name], errors="coerce").to_numpy(float)
            missing = ~np.isfinite(raw)
            values = np.log1p(np.maximum(raw, 0))
            stat = self.statistics[name]
            values = np.where(missing, stat["median"], values)
            columns.extend(
                [(values - stat["mean"]) / stat["std"], missing.astype(float)]
            )
        numbers = np.column_stack(columns).astype("float32")
        categories = np.column_stack(
            [
                frame[c].astype(str).map(self.vocab[c]).fillna(0).to_numpy("int64")
                for c in self.categorical
            ]
        )
        return numbers, categories

    def to_json(self) -> dict:
        return {
            "numeric": self.numeric,
            "categorical": self.categorical,
            "statistics": self.statistics,
            "vocab": self.vocab,
        }


def partition(component: str, group: str, seed: int) -> str:
    """A hardware model has the same split in all datasets for this seed."""
    value = (
        int(hashlib.sha256(f"{seed}|{component}|{group}".encode()).hexdigest()[:16], 16)
        / 16**16
    )
    return "train" if value < 0.64 else "validation" if value < 0.8 else "test"


def split_task(
    task: Task, seed: int, protocol: str = "unknown_model"
) -> tuple[dict[str, pd.DataFrame], dict]:
    f = task.frame.copy()
    informative = f[task.numeric].notna().any(axis=1)
    missing = int((~informative).sum())
    f = f[informative].copy()
    f["split"] = f.group.map(lambda key: partition(task.component, key, seed))
    definition = "Canonical model withheld across all workloads/versions."
    if protocol == "family_holdout":
        if task.component == "GPU":
            held = (
                f.get("architecture_group", pd.Series("", index=f.index))
                .fillna("")
                .str.contains("blackwell", case=False)
            )
            definition = "All Blackwell GPU models; architecture labels are not prediction inputs."
        elif task.component == "CPU":
            held = f.group.str.contains(r"core i[3579]\s+12\d", regex=True)
            definition = "Intel Core 12th-generation SKU family; a product generation, not a proof of wholly unseen microarchitecture."
        elif task.component == "RAM":
            held = f.generation.eq("DDR5")
            definition = "All DDR5 models withheld; train/validation contain earlier DDR generations only."
        else:
            held = f.vendor.eq("samsung")
            definition = "Samsung manufacturer withheld; stronger than unseen SSD model, but not a storage technology generation."
        held_groups = set(f.loc[held, "group"])
        f["split"] = f["split"].replace({"test": "train"})
        f.loc[f.group.isin(held_groups), "split"] = "test"
    splits = {
        part: f[f.split.eq(part)].copy() for part in ("train", "validation", "test")
    }
    report = {
        "seed": seed,
        "protocol": protocol,
        "holdout_definition": definition,
        "excluded_no_numeric_evidence": missing,
        "counts": {
            part: {"rows": len(rows), "groups": rows.group.nunique()}
            for part, rows in splits.items()
        },
    }
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if set(splits[a].group) & set(splits[b].group):
            raise AssertionError("Hardware leakage")
    if any(rows.group.nunique() < 5 for rows in splits.values()):
        raise ValueError(f"Insufficient independent groups: {report['counts']}")
    # Do not silently extrapolate a completely unseen benchmark context.
    known = set(splits["train"].context)
    report["excluded_unseen_context"] = {}
    for part in ("validation", "test"):
        valid = splits[part].context.isin(known)
        report["excluded_unseen_context"][part] = int((~valid).sum())
        splits[part] = splits[part][valid].copy()
        if len(splits[part]) == 0:
            raise ValueError(f"No supported {part} context")
    return splits, report


def metrics(frame: pd.DataFrame, predicted: np.ndarray, higher: bool | None) -> dict:
    measured = frame.target.to_numpy(float)
    predicted = np.asarray(predicted, dtype=float)
    if not np.isfinite(predicted).all() or not (predicted > 0).all():
        raise ValueError("Non-finite/non-positive predictions")
    ape = np.abs(predicted - measured) / measured * 100
    by_group = (
        pd.DataFrame({"group": frame.group.to_numpy(), "ape": ape})
        .groupby("group")
        .ape.mean()
    )
    result = {
        "rows": len(frame),
        "groups": int(frame.group.nunique()),
        "MAPE_percent": float(ape.mean()),
        "macro_group_MAPE_percent": float(by_group.mean()),
        "median_APE_percent": float(np.median(ape)),
        "p95_APE_percent": float(np.percentile(ape, 95)),
        "MAE": float(np.abs(predicted - measured).mean()),
        "R2": float(r2_score(measured, predicted)),
    }
    ranks = []
    regrets = []
    ranking_columns = ["context", *(["os"] if "os" in frame else [])]
    ranked = frame[["group", *ranking_columns]].copy()
    ranked["measured"] = measured
    ranked["predicted"] = predicted
    for _, rows in ranked.groupby(ranking_columns, sort=False):
        rows = rows.groupby("group", as_index=False)[["measured", "predicted"]].median()
        if len(rows) < 3:
            continue
        if rows.measured.nunique() > 1 and rows.predicted.nunique() > 1:
            ranks.append(float(spearmanr(rows.measured, rows.predicted).statistic))
        if higher is not None:
            best = rows.measured.max() if higher else rows.measured.min()
            selected = rows.loc[
                rows.predicted.idxmax() if higher else rows.predicted.idxmin(),
                "measured",
            ]
            regrets.append(
                float(1 - selected / best if higher else 1 - best / selected)
            )
    result["context_macro_Spearman"] = float(np.mean(ranks)) if ranks else None
    result["selection_regret_percent"] = (
        float(np.mean(regrets) * 100) if regrets else None
    )
    result["ranking_contexts"] = len(ranks)
    return result


def tensors(
    encoder: FeatureEncoder, frame: pd.DataFrame, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    x, c = encoder.transform(frame)
    return torch.from_numpy(x).to(device), torch.from_numpy(c).to(device)


def predict(
    model: PerformanceModel,
    values: tuple[torch.Tensor, torch.Tensor],
    mean: float,
    scale: float,
    batch: int,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(values[0]), batch):
            logits = model(
                values[0][start : start + batch], values[1][start : start + batch]
            ).float()
            predictions.extend(
                torch.exp((logits * scale + mean).clamp(-20, 30)).cpu().numpy().tolist()
            )
    return np.asarray(predictions)


def transformer(
    task: Task, splits: dict, directory: Path, seed: int, args: argparse.Namespace
) -> tuple[dict, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device)
    encoder = FeatureEncoder().fit(splits["train"], task.numeric, task.categorical)
    values = {name: tensors(encoder, rows, device) for name, rows in splits.items()}
    log_target = np.log(splits["train"].target.to_numpy(float))
    mean, scale = float(log_target.mean()), max(float(log_target.std()), 0.1)
    targets = torch.tensor(
        (log_target - mean) / scale, dtype=torch.float32, device=device
    )
    config = ModelConfig(
        values["train"][0].shape[1],
        [len(encoder.vocab[c]) for c in encoder.categorical],
        d_model=24,
        heads=4,
        layers=1,
        dropout=0.1,
    )
    model = PerformanceModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.SmoothL1Loss()
    best_score = math.inf
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(targets), device=device)
        total = 0
        for start in range(0, len(targets), args.batch_size):
            index = order[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(values["train"][0][index], values["train"][1][index])
            loss = loss_fn(output, targets[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total += float(loss.detach()) * len(index)
        val = predict(model, values["validation"], mean, scale, args.batch_size)
        # Select checkpoints by hardware-equal log error on validation only.
        error = np.abs(
            np.log(val) - np.log(splits["validation"].target.to_numpy(float))
        )
        score = float(
            pd.DataFrame({"g": splits["validation"].group.to_numpy(), "error": error})
            .groupby("g")
            .error.mean()
            .mean()
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(targets),
                "validation_macro_log_mae": score,
            }
        )
        if score < best_score - 1e-4:
            best_score = score
            best_epoch = epoch
            stale = 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
        if epoch % 20 == 0:
            print(
                f"  {task.name} seed={seed} epoch={epoch} validation_log_mae={score:.4f}",
                flush=True,
            )
        if stale >= args.patience and epoch >= 15:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    predictions = {
        name: predict(model, values[name], mean, scale, args.batch_size)
        for name in ("validation", "test")
    }
    scores = {
        name: metrics(splits[name], predictions[name], task.higher_is_better)
        for name in predictions
    }
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, directory / "transformer.pt")
    (directory / "encoder.json").write_text(json.dumps(encoder.to_json(), indent=2))
    pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
    info = {
        "model_config": asdict(config),
        "target_log_mean": mean,
        "target_log_scale": scale,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "seconds": time.monotonic() - started,
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "input_numeric_features": encoder.numeric,
        "input_categorical_features": encoder.categorical,
        "benchmark": task.benchmark,
        "unit": task.unit,
        "higher_is_better": task.higher_is_better,
        "notes": task.notes,
        "test_used_for_checkpoint_selection": False,
    }
    (directory / "model_info.json").write_text(json.dumps(info, indent=2))
    return scores, predictions


def baselines(
    task: Task, splits: dict, directory: Path, seed: int
) -> tuple[dict, dict]:
    train = splits["train"]
    context_medians = train.groupby("context").target.median()
    median_predictions = {
        name: splits[name]
        .context.map(context_medians)
        .fillna(train.target.median())
        .to_numpy(float)
        for name in ("validation", "test")
    }
    encoder = FeatureEncoder().fit(train, task.numeric, task.categorical)
    features = {}
    for name, rows in splits.items():
        x, _ = encoder.transform(rows)
        out = pd.DataFrame(x, columns=[f"n{i}" for i in range(x.shape[1])])
        for col in task.categorical:
            out[col] = rows[col].astype(str).to_numpy()
        features[name] = out
    regressor = CatBoostRegressor(
        iterations=350,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=seed,
        verbose=False,
        thread_count=4,
        allow_writing_files=False,
    )
    regressor.fit(
        features["train"],
        np.log(train.target),
        cat_features=task.categorical,
        eval_set=(features["validation"], np.log(splits["validation"].target)),
        early_stopping_rounds=35,
        use_best_model=True,
    )
    cat_predictions = {
        name: np.exp(np.clip(regressor.predict(features[name]), -20, 30))
        for name in ("validation", "test")
    }
    directory.mkdir(parents=True, exist_ok=True)
    regressor.save_model(str(directory / "catboost.cbm"))
    results = {}
    for model_name, predictions in (
        ("context_median", median_predictions),
        ("catboost", cat_predictions),
    ):
        results[model_name] = {
            part: metrics(splits[part], values, task.higher_is_better)
            for part, values in predictions.items()
        }
    return results, {"context_median": median_predictions, "catboost": cat_predictions}


def run(task: Task, seed: int, output: Path, args: argparse.Namespace) -> list[dict]:
    directory = output / task.name / f"seed_{seed}"
    splits, report = split_task(task, seed, getattr(args, "protocol", "unknown_model"))
    directory.mkdir(parents=True, exist_ok=False)
    membership = pd.concat(
        [f[["group", "context", "split"]] for f in splits.values()]
    ).drop_duplicates()
    membership.to_csv(directory / "split_membership.csv.gz", index=False)
    (directory / "split_report.json").write_text(json.dumps(report, indent=2))
    print(
        f"TRAIN {task.name} seed={seed} rows="
        + str({k: len(v) for k, v in splits.items()}),
        flush=True,
    )
    baseline_scores, baseline_predictions = baselines(task, splits, directory, seed)
    transformer_scores, transformer_predictions = transformer(
        task, splits, directory, seed, args
    )
    scores = {**baseline_scores, "transformer": transformer_scores}
    (directory / "metrics.json").write_text(json.dumps(scores, indent=2))
    for part in ("validation", "test"):
        prediction_columns = ["group", "context", "target"]
        if "os" in splits[part]:
            prediction_columns.append("os")
        f = splits[part][prediction_columns].copy()
        f["transformer"] = transformer_predictions[part]
        for model, predicted in baseline_predictions.items():
            f[model] = predicted[part]
        f.to_csv(directory / f"{part}_predictions.csv.gz", index=False)
    results = []
    for model, by_part in scores.items():
        for part, values in by_part.items():
            results.append(
                {
                    "task": task.name,
                    "protocol": getattr(args, "protocol", "unknown_model"),
                    "component": task.component,
                    "benchmark": task.benchmark,
                    "unit": task.unit,
                    "seed": seed,
                    "model": model,
                    "partition": part,
                    **values,
                }
            )
    print(
        f"DONE {task.name} seed={seed} test_MAPE="
        + str({k: round(v["test"]["MAPE_percent"], 2) for k, v in scores.items()}),
        flush=True,
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 17, 73])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--prepared-tasks", type=Path)
    parser.add_argument(
        "--protocol",
        choices=("unknown_model", "family_holdout"),
        default="unknown_model",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.prepared_tasks:
        descriptors = json.loads(
            (args.prepared_tasks / "task_descriptors.json").read_text()
        )
        tasks = [
            Task(
                **{
                    **d,
                    "frame": pd.read_csv(args.prepared_tasks / f"{d['name']}.csv.gz"),
                }
            ).clean()
            for d in descriptors
        ]
        audit = audit_sources()
    else:
        print("Preparing local datasets and specification matches...", flush=True)
        tasks, audit = load_tasks()
    if args.tasks:
        tasks = [t for t in tasks if t.name in args.tasks]
    prepared = args.output / "prepared_tasks"
    prepared.mkdir()
    descriptors = []
    for task in tasks:
        task.frame.to_csv(prepared / f"{task.name}.csv.gz", index=False)
        descriptors.append({k: v for k, v in task.__dict__.items() if k != "frame"})
    (prepared / "task_descriptors.json").write_text(json.dumps(descriptors, indent=2))
    pd.DataFrame(audit).to_csv(args.output / "dataset_audit.csv", index=False)
    (args.output / "run_config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "output": str(args.output),
                "prepared_tasks": str(args.prepared_tasks)
                if args.prepared_tasks
                else None,
                "split_policy": "SHA256(seed|component|canonical-model); 64/16/20 train/validation/test; same model across datasets shares a partition; no target-derived features",
                "test_is_unknown_model_not_guaranteed_unknown_architecture": True,
            },
            indent=2,
        )
    )
    results = []
    failures = []
    for task in tasks:
        for seed in args.seeds:
            try:
                results.extend(run(task, seed, args.output, args))
                pd.DataFrame(results).to_csv(
                    args.output / "comparison.csv", index=False
                )
            except (
                ValueError,
                RuntimeError,
                KeyError,
                TypeError,
                AssertionError,
                OSError,
                CatBoostError,
            ) as exc:
                failures.append({"task": task.name, "seed": seed, "error": str(exc)})
                print(f"FAILED {task.name} seed={seed}: {exc}", flush=True)
                import traceback

                traceback.print_exc()
                (args.output / "failures.json").write_text(
                    json.dumps(failures, indent=2)
                )
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2))
    if results:
        frame = pd.DataFrame(results)
        summary = frame.groupby(
            ["task", "component", "model", "partition"], as_index=False
        ).agg(
            seeds=("seed", "nunique"),
            MAPE_mean=("MAPE_percent", "mean"),
            MAPE_std=("MAPE_percent", "std"),
            macro_MAPE_mean=("macro_group_MAPE_percent", "mean"),
            median_APE_mean=("median_APE_percent", "mean"),
            p95_APE_mean=("p95_APE_percent", "mean"),
            Spearman_mean=("context_macro_Spearman", "mean"),
            regret_mean=("selection_regret_percent", "mean"),
        )
        summary.to_csv(args.output / "summary.csv", index=False)
    print(
        f"Finished: {len(results)} metric rows; {len(failures)} failed runs. Output: {args.output}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
