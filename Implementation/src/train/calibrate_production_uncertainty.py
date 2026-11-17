"""Create model-matched retrospective split-conformal runtime artifacts.

The deployed models were fit on their original Train+Validation partitions.
Their saved production Test predictions are split by canonical hardware group
into Calibration and Audit subsets. Calibration labels choose q90; Audit labels
only report coverage. These are retrospective experimental intervals because the
historical Test results have already been inspected during project development.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from Implementation.src.runtime.model_inference import DEFAULT_BUNDLE


def finite_quantile(values: np.ndarray, confidence: float) -> float:
    ordered = np.sort(np.asarray(values, dtype=float))
    if not len(ordered) or not np.isfinite(ordered).all():
        raise ValueError("Calibration scores must be finite and non-empty")
    rank = min(len(ordered), math.ceil((len(ordered) + 1) * confidence))
    return float(ordered[rank - 1])


def group_split(groups: list[str], task: str, seed: int) -> tuple[set[str], set[str]]:
    ordered = sorted(
        set(groups),
        key=lambda group: hashlib.sha256(
            f"{seed}|{task}|{group}".encode()
        ).hexdigest(),
    )
    cut = max(1, min(len(ordered) - 1, math.ceil(len(ordered) / 2)))
    return set(ordered[:cut]), set(ordered[cut:])


def coverage(values: pd.Series, q: float) -> float:
    return float(values.le(q).mean())


def section(calibration: pd.DataFrame, audit: pd.DataFrame, confidence: float) -> dict:
    row_q = finite_quantile(calibration.error.to_numpy(), confidence)
    calibration_max = calibration.groupby("group").error.max()
    audit_max = audit.groupby("group").error.max()
    group_q = finite_quantile(calibration_max.to_numpy(), confidence)
    return {
        "row": {
            "q_abs_log": row_q,
            "lower_factor": math.exp(-row_q),
            "upper_factor": math.exp(row_q),
            "calibration_rows": len(calibration),
            "calibration_groups": int(calibration.group.nunique()),
            "audit_rows": len(audit),
            "audit_groups": int(audit.group.nunique()),
            "audit_coverage": coverage(audit.error, row_q),
        },
        "hardware_all_contexts": {
            "q_abs_log": group_q,
            "lower_factor": math.exp(-group_q),
            "upper_factor": math.exp(group_q),
            "calibration_groups": len(calibration_max),
            "audit_groups": len(audit_max),
            "audit_coverage": coverage(audit_max, group_q),
        },
    }


def calibrate(directory: Path, confidence: float, seed: int) -> dict:
    info = json.loads((directory / "model_info.json").read_text())
    references = json.loads((directory / "references.json").read_text())
    frame = pd.read_csv(directory / "test_predictions.csv.gz")
    required = {"group", "target", "catboost", *references["conditions"]}
    if not required.issubset(frame):
        raise ValueError(f"Missing prediction columns: {sorted(required - set(frame))}")
    frame = frame[
        frame.target.gt(0)
        & frame.catboost.gt(0)
        & np.isfinite(frame.target)
        & np.isfinite(frame.catboost)
    ].copy()
    frame["error"] = np.abs(np.log(frame.target) - np.log(frame.catboost))
    calibration_groups, audit_groups = group_split(
        frame.group.astype(str).tolist(), info["task"], seed
    )
    calibration = frame[frame.group.astype(str).isin(calibration_groups)].copy()
    audit = frame[frame.group.astype(str).isin(audit_groups)].copy()
    if min(calibration.group.nunique(), audit.group.nunique()) < 5:
        raise ValueError("At least five Calibration and Audit groups are required")
    global_section = section(calibration, audit, confidence)
    contexts = []
    keys = list(references["conditions"])
    grouped_key = keys[0] if len(keys) == 1 else keys
    for condition, calibration_rows in calibration.groupby(grouped_key, dropna=False):
        values = condition if isinstance(condition, tuple) else (condition,)
        matching = np.ones(len(audit), dtype=bool)
        for key, value in zip(keys, values):
            matching &= audit[key].astype(str).eq(str(value)).to_numpy()
        audit_rows = audit[matching]
        if calibration_rows.group.nunique() < 20 or audit_rows.group.nunique() < 5:
            continue
        calibrated = section(calibration_rows, audit_rows, confidence)
        contexts.append(
            {
                "conditions": {key: str(value) for key, value in zip(keys, values)},
                **calibrated,
            }
        )
    model_sha = hashlib.sha256((directory / "catboost.cbm").read_bytes()).hexdigest()
    artifact = {
        "schema_version": 1,
        "task": info["task"],
        "metric": info["metric"],
        "model_sha256": model_sha,
        "confidence": confidence,
        "score": "absolute_log_error",
        "status": "EXPERIMENTAL_RETROSPECTIVE_SPLIT_CONFORMAL",
        "calibration_seed": seed,
        "model_fitted_partitions": info["fitted_partitions"],
        "calibration_source": "held-out production test_predictions split by canonical hardware group",
        "test_labels_used_for_model_fit": False,
        "condition_keys": keys,
        "global": global_section,
        "contexts": contexts,
        "limitations": [
            "Historical Test results were previously inspected during project development; validate on a new untouched hardware release before claiming prospective coverage.",
            "Coverage assumes future hardware is sufficiently exchangeable with Calibration hardware; architecture or market shifts can invalidate it.",
            "The row interval is a practical per-context range. Repeated contexts per hardware are dependent; hardware_all_contexts is the conservative group-level range.",
        ],
    }
    (directory / "uncertainty.json").write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False)
    )
    return {
        "task": info["task"],
        "metric": info["metric"],
        "calibration_groups": global_section["row"]["calibration_groups"],
        "audit_groups": global_section["row"]["audit_groups"],
        "row_lower_factor": global_section["row"]["lower_factor"],
        "row_upper_factor": global_section["row"]["upper_factor"],
        "row_audit_coverage": global_section["row"]["audit_coverage"],
        "group_lower_factor": global_section["hardware_all_contexts"]["lower_factor"],
        "group_upper_factor": global_section["hardware_all_contexts"]["upper_factor"],
        "group_audit_coverage": global_section["hardware_all_contexts"]["audit_coverage"],
        "context_intervals": len(contexts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--variant", default="production")
    parser.add_argument("--confidence", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if not 0 < args.confidence < 1:
        raise ValueError("confidence must be between zero and one")
    rows = []
    for task in sorted(args.bundle.iterdir()):
        directory = task / args.variant
        if (directory / "test_predictions.csv.gz").is_file():
            rows.append(calibrate(directory, args.confidence, args.seed))
    if not rows:
        raise FileNotFoundError("No production Test predictions were found")
    summary = args.summary or args.bundle / "uncertainty_summary.csv"
    pd.DataFrame(rows).to_csv(summary, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
