"""Evaluate explicit component features with one consistent CatBoost release/seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from Implementation.src.model.catboost_predict import predict_rows
from Implementation.src.model.component_scoring import PROFILES, score_build
from Implementation.src.train.catboost_train import SELECTION


def evaluate_build(bundle: Path, seed: int, build: dict, profile: str) -> dict:
    measured = {}
    for task, (metric, _) in SELECTION.items():
        component = (
            "CPU"
            if metric.startswith("cpu_")
            else "GPU"
            if metric.startswith("gpu_")
            else "RAM"
            if metric.startswith("ram_")
            else "SSD"
            if metric.startswith("ssd_")
            else "HDD"
        )
        features = build.get("features", {}).get(component)
        if features is None:
            continue
        # Scene/API settings are explicit, never chosen for their predicted score.
        row = {**features, **build.get("conditions", {}).get(metric, {})}
        directory = bundle / task / f"seed_{seed}"
        try:
            predicted = predict_rows(directory, pd.DataFrame([row]))
            measured[metric] = json.loads(predicted.to_json(orient="records"))[0]
        except (ValueError, FileNotFoundError) as exc:
            measured[metric] = {"status": "UNAVAILABLE", "reason": str(exc)}
    result = score_build({**build, "metrics": measured}, profile)
    result["component_predictions"] = measured
    result["example_only"] = bool(build.get("example_only", False))
    result["compatibility_note"] = (
        "Compatibility booleans are supplied by the caller; this module checks capacity thresholds but does not resolve sockets, BIOS, physical fit or electrical compatibility from product names."
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=list(PROFILES), default="balanced_compute")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Output must not overwrite input")
    result = evaluate_build(
        args.bundle, args.seed, json.loads(args.input.read_text()), args.profile
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "total_performance_score",
                    "component_scores",
                    "example_only",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
