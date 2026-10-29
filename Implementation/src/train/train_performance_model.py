
"""Train/evaluate a per-scene CPU/GPU Blender-performance Transformer.

separate processed datasets into two parts(train, validate)
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from Implementation.src.model.performance_model import BlenderTransformer, Config


NUMBERS = [
    "host_cpu_cores", "host_cpu_threads", "selected_cpu_cores",
    "selected_cpu_threads", "gpu_count", "cpu_selected",
    "gpu_fp32_tflops", "gpu_bandwidth_gb_s", "gpu_vram_min_gb",
    "gpu_power_w", "gpu_cuda_cores", "gpu_rt_cores",
]

CATEGORIES = [
    "device_kind",
    "backend",
    "os",
    "blender_version",
    "scene_name",
    "suite_id",
]


def read_data(path, metric, verified_only, min_evidence):
    frame = pd.read_csv(path, low_memory=False)

    frame = frame[frame["metric"].eq(metric)].copy()

    if verified_only:
        frame = frame[
            pd.to_numeric(
                frame["context_verified"],
                errors="coerce",
            ).eq(1)
        ]

    frame["target"] = pd.to_numeric(
        frame["target"], errors="coerce"
    )

    frame = frame[
        np.isfinite(frame["target"])
        & (frame["target"] > 0)
    ].copy()

    for name in NUMBERS:
        frame[name] = pd.to_numeric(
            frame[name], errors="coerce"
        )

    if min_evidence:
        kind = frame["device_kind"]

        cpu_ok = frame[
            ["selected_cpu_cores", "selected_cpu_threads"]
        ].notna().all(axis=1)

        gpu_ok = frame[
            [
                "gpu_fp32_tflops",
                "gpu_bandwidth_gb_s",
                "gpu_vram_min_gb",
            ]
        ].notna().all(axis=1)

        keep = (
            ((kind == "CPU") & cpu_ok)
            | ((kind == "GPU") & gpu_ok)
            | ((kind == "MIXED") & cpu_ok & gpu_ok)
        )

        frame = frame[keep].copy()

    if frame.empty:
        raise ValueError(
            "No rows satisfy the selected metric/evidence conditions"
        )

    return frame.reset_index(drop=True)


class DisjointSet:
    """Tie together runs containing a shared selected CPU/GPU, including multi-device runs."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)

        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])

        return self.parent[x]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            self.parent[root_b] = root_a


def add_hardware_groups(frame):
    union = DisjointSet()
    by_combo = {}

    for encoded in frame["selected_hardware"].drop_duplicates():
        devices = json.loads(encoded)

        if not devices:
            raise ValueError(
                "A retained benchmark must have selected hardware"
            )

        for device in devices[1:]:
            union.union(devices[0], device)

        by_combo[encoded] = devices[0]

    mapping = {
        combo: union.find(device)
        for combo, device in by_combo.items()
    }

    result = frame.copy()

    result["group_id"] = (
        result["selected_hardware"].map(mapping)
    )

    return result


def split_groups(frame, seed):
    groups = frame["group_id"].drop_duplicates().to_numpy()

    if len(groups) < 8:
        raise ValueError(
            f"Only {len(groups)} independent hardware groups; need >=8"
        )

    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=seed,
    )

    trv_idx, te_idx = next(
        outer.split(groups, groups=groups)
    )

    trv = groups[trv_idx]
    test_groups = set(groups[te_idx])

    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=seed + 1,
    )

    tr_idx, va_idx = next(
        inner.split(trv, groups=trv)
    )

    names = {
        "train": set(trv[tr_idx]),
        "validation": set(trv[va_idx]),
        "test": test_groups,
    }

    parts = {
        label: frame[
            frame["group_id"].isin(keys)
        ].copy()
        for label, keys in names.items()
    }

    assert all(
        not subset.empty
        for subset in parts.values()
    )

    assert all(
        not (names[a] & names[b])
        for a, b in [
            ("train", "test"),
            ("train", "validation"),
            ("validation", "test"),
        ]
    )

    return parts


def median_training_cells(frame):
    """Only training rows are aggregated: never aggregate train+test first."""

    keys = [
        "selected_hardware",
        "group_id",
        *CATEGORIES,
        "host_cpu_cores",
        "host_cpu_threads",
        "selected_cpu_cores",
        "selected_cpu_threads",
    ]

    aggs = {"target": "median"}

    aggs.update({
        name: "first"
        for name in NUMBERS
        if name not in keys
    })

    result = (
        frame.groupby(
            keys,
            dropna=False,
            sort=False,
        )
        .agg(aggs)
        .reset_index()
    )

    return result


class Encoder:
    def __init__(self):
        self.stats = {}
        self.vocabulary = {}

    def fit(self, train):
        for name in NUMBERS:
            values = pd.to_numeric(
                train[name], errors="coerce"
            ).to_numpy(dtype=float)

            values = np.where(
                values >= 0, values, np.nan
            )

            valid = np.log1p(
                values[np.isfinite(values)]
            )

            if len(valid):
                self.stats[name] = dict(
                    median=float(np.median(valid)),
                    mean=float(np.mean(valid)),
                    std=max(float(np.std(valid)), 1e-6),
                )
            else:
                self.stats[name] = dict(
                    median=0.0,
                    mean=0.0,
                    std=1.0,
                )

        for name in CATEGORIES:
            strings = (
                train[name]
                .fillna("UNKNOWN")
                .astype(str)
            )

            self.vocabulary[name] = {
                s: i + 1
                for i, s in enumerate(
                    sorted(strings.unique())
                )
            }

        return self

    def transform(self, frame):
        numeric = []

        for name in NUMBERS:
            state = self.stats[name]

            original = pd.to_numeric(
                frame[name], errors="coerce"
            ).to_numpy(dtype=float)

            original = np.where(
                original >= 0,
                original,
                np.nan,
            )

            missing = ~np.isfinite(original)

            logged = np.log1p(
                np.where(missing, 0.0, original)
            )

            logged[missing] = state["median"]

            numeric.extend([
                (
                    (logged - state["mean"])
                    / state["std"]
                ),
                missing.astype(float),
            ])

        X_num = np.column_stack(numeric).astype("float32")

        X_cat = np.column_stack([
            (
                frame[name]
                .fillna("UNKNOWN")
                .astype(str)
                .map(self.vocabulary[name])
                .fillna(0)
                .to_numpy("int64")
            )
            for name in CATEGORIES
        ])

        return X_num, X_cat

    def to_dict(self):
        return dict(
            stats=self.stats,
            vocabulary=self.vocabulary,
        )


def evaluate(
    model,
    rows,
    encoder,
    mu,
    sigma,
    device,
    batch_size,
):
    model.eval()

    num, cats = encoder.transform(rows)

    predictions = []

    with torch.inference_mode():
        for first in range(0, len(rows), batch_size):
            end = first + batch_size

            x = torch.from_numpy(
                num[first:end]
            ).to(device)

            c = torch.from_numpy(
                cats[first:end]
            ).to(device)

            z = model(x, c).cpu().numpy()

            predictions.extend(
                np.exp(
                    np.clip(mu + sigma * z, -20, 35)
                )
            )

    return np.asarray(predictions)


def group_log_mae(rows, predicted):
    log_errors = np.abs(
        np.log(predicted)
        - np.log(rows["target"].to_numpy(float))
    )

    return float(
        pd.DataFrame({
            "group": rows["group_id"].to_numpy(),
            "error": log_errors,
        })
        .groupby("group")["error"]
        .mean()
        .mean()
    )


def results_metrics(rows, predicted):
    actual = rows["target"].to_numpy(float)

    ape = np.abs(actual - predicted) / actual

    by_group = (
        pd.DataFrame({
            "group": rows["group_id"].to_numpy(),
            "ape": ape,
        })
        .groupby("group")["ape"]
        .mean()
    )

    return dict(
        rows=len(rows),
        unique_hardware_groups=rows["group_id"].nunique(),
        MAE=float(np.mean(np.abs(actual - predicted))),
        MAPE_percent=float(100 * ape.mean()),
        macro_group_MAPE_percent=float(
            100 * by_group.mean()
        ),
        median_APE_percent=float(
            100 * np.median(ape)
        ),
        p95_APE_percent=float(
            100 * np.quantile(ape, .95)
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("--data", type=Path, required=True)

    p.add_argument(
        "--metric",
        choices=[
            "samples_per_minute",
            "render_time_seconds",
        ],
        default="samples_per_minute",
    )

    p.add_argument("--out", type=Path, required=True)

    p.add_argument(
        "--verified-only",
        action="store_true",
    )

    p.add_argument(
        "--min-evidence",
        action="store_true",
        help="Restrict training to adequate hardware specifications",
    )

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    args = p.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {args.out}"
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable; use --device cpu"
        )

    data = add_hardware_groups(
        read_data(
            args.data,
            args.metric,
            args.verified_only,
            args.min_evidence,
        )
    )

    parts = split_groups(
        data,
        args.seed,
    )

    train = median_training_cells(
        parts["train"]
    )

    encoder = Encoder().fit(train)

    X, C = encoder.transform(train)

    # Target scaling is fitted only on train.
    log_y = np.log(
        train["target"].to_numpy(float)
    )

    mu = float(log_y.mean())
    sigma = max(float(log_y.std()), 1e-6)

    Y = (
        (log_y - mu) / sigma
    ).astype("float32")

    counts = (
        train.groupby("group_id")["group_id"]
        .transform("size")
        .to_numpy(float)
    )

    W = (1 / counts).astype("float32")
    W /= W.mean()

    cfg = Config(
        n_numbers=len(X[0]),
        category_sizes=[
            len(encoder.vocabulary[n])
            for n in CATEGORIES
        ],
        width=args.width,
        heads=args.heads,
        layers=args.layers,
    )

    model = BlenderTransformer(cfg).to(device)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(C),
            torch.from_numpy(Y),
            torch.from_numpy(W),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01,
    )

    best = float("inf")
    best_state = None
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for xb, cb, yb, wb in loader:
            xb, cb, yb, wb = (
                x.to(device)
                for x in (xb, cb, yb, wb)
            )

            optimizer.zero_grad(set_to_none=True)

            predicted = model(xb, cb)

            loss = (
                nn.functional.smooth_l1_loss(
                    predicted,
                    yb,
                    reduction="none",
                )
                * wb
            ).mean()

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )

            optimizer.step()

            losses.append(
                float(loss.detach().cpu())
            )

        vp = evaluate(
            model,
            parts["validation"],
            encoder,
            mu,
            sigma,
            device,
            args.batch_size,
        )

        val_error = group_log_mae(
            parts["validation"],
            vp,
        )

        history.append(
            dict(
                epoch=epoch,
                training_loss=float(np.mean(losses)),
                validation_group_log_mae=val_error,
            )
        )

        print(
            f"epoch {epoch:03d} "
            f"loss={np.mean(losses):.4f} "
            f"validation_log_error={val_error:.4f}",
            flush=True,
        )

        if val_error < best:
            best = val_error
            best_epoch = epoch
            best_state = copy.deepcopy(
                model.state_dict()
            )

        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_state)

    # Evaluate test only after validation-based selection.
    tp = evaluate(
        model,
        parts["test"],
        encoder,
        mu,
        sigma,
        device,
        args.batch_size,
    )

    report = dict(
        metric=args.metric,
        device=device,
        best_epoch=best_epoch,
        split={
            name: {
                "rows": len(sub),
                "hardware_groups": int(
                    sub["group_id"].nunique()
                ),
            }
            for name, sub in parts.items()
        },
        validation=results_metrics(
            parts["validation"],
            evaluate(
                model,
                parts["validation"],
                encoder,
                mu,
                sigma,
                device,
                args.batch_size,
            ),
        ),
        test=results_metrics(
            parts["test"],
            tp,
        ),
        caveat=(
            "Per-scene benchmark regression, "
            "not whole-PC performance or validated "
            "unseen-build predictions"
        ),
    )

    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2)
    )

    (args.out / "encoder.json").write_text(
        json.dumps(
            encoder.to_dict(),
            indent=2,
        )
    )

    pd.DataFrame(history).to_csv(
        args.out / "history.csv",
        index=False,
    )

    result_table = parts["test"][
        [
            "group_id",
            "device_kind",
            "backend",
            "blender_version",
            "scene_name",
            "target",
        ]
    ].copy()

    result_table["prediction"] = tp

    result_table.to_csv(
        args.out / "test_predictions.csv.gz",
        index=False,
    )

    torch.save(
        dict(
            model_state=model.state_dict(),
            config=vars(cfg),
            target_mean=mu,
            target_std=sigma,
            metric=args.metric,
        ),
        args.out / "model.pt",
    )

    # Training and validation curves.
    h = pd.DataFrame(history)

    plt.figure()

    plt.plot(
        h["epoch"],
        h["training_loss"],
        label="train weighted SmoothL1",
    )

    plt.plot(
        h["epoch"],
        h["validation_group_log_mae"],
        label="validation log MAE",
    )

    plt.legend()
    plt.xlabel("Epoch")

    plt.savefig(
        args.out / "training_curve.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    # Measured vs predicted.
    plt.figure()

    plt.scatter(
        parts["test"]["target"],
        tp,
        s=5,
        alpha=0.35,
    )

    low = min(
        parts["test"]["target"].min(),
        tp.min(),
    )

    high = max(
        parts["test"]["target"].max(),
        tp.max(),
    )

    plt.plot(
        [low, high],
        [low, high],
        linestyle="--",
    )

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("Measured benchmark value")
    plt.ylabel("Predicted benchmark value")

    plt.savefig(
        args.out / "measured_vs_predicted.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    print(json.dumps(report, indent=2))
    print("Saved to:", args.out)


if __name__ == "__main__":
    main()
