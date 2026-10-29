"""Versioned recommendation utility, conditional on capacity/compatibility checks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SCORE_VERSION = "component_utility_v1"
PROFILES = {
    "balanced_compute": {"cpu_single": 0.15, "cpu_multi": 0.35, "gpu_compute": 0.50},
    "cpu_compute": {"cpu_single": 0.30, "cpu_multi": 0.70},
    "cpu_render": {"cpu_render": 1.0},
    "gpu_render": {"gpu_render": 1.0},
    "full_components_experimental": {
        "cpu_single": 0.06,
        "cpu_multi": 0.14,
        "gpu_compute": 0.50,
        "ram_read": 0.06,
        "ram_write": 0.06,
        "ram_latency": 0.03,
        "ssd_diskmark": 0.15,
    },
}
PARTS = {
    "CPU": {"cpu_single": 0.3, "cpu_multi": 0.7},
    "CPU_render": {"cpu_render": 1.0},
    "GPU_compute": {"gpu_compute": 1.0},
    "GPU_render": {"gpu_render": 1.0},
    "RAM": {"ram_read": 0.4, "ram_write": 0.4, "ram_latency": 0.2},
    "SSD": {"ssd_diskmark": 1.0},
    "HDD": {"hdd_diskmark": 1.0},
}
COMPATIBILITY = ("socket", "memory", "pcie", "case_fit", "psu", "cooling")
CAPACITIES = ("ram_gb", "vram_gb", "storage_gb")
DIRECTIONS = {
    metric: metric != "ram_latency" for part in PARTS.values() for metric in part
}


def positive(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Expected a positive finite number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a positive finite number")
    return value


def relative_score(measurement: dict) -> float:
    value, reference = (
        positive(measurement["value"]),
        positive(measurement["reference"]),
    )
    if type(measurement.get("higher_is_better")) is not bool:
        raise ValueError("higher_is_better must be boolean")
    context = measurement.get("context_signature")
    if not context or context != measurement.get("reference_context_signature"):
        raise ValueError(
            "Measurement and reference must have the same benchmark conditions"
        )
    if measurement.get("status") not in ("EXPERIMENTAL_PREDICTION", "MEASURED", "DEMO"):
        raise ValueError("Unsupported prediction status")
    score = 100 * (
        value / reference if measurement["higher_is_better"] else reference / value
    )
    return positive(score)


def capacity(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Capacity must be finite and nonnegative")
    if not math.isfinite(value) or value < 0:
        raise ValueError("Capacity must be finite and nonnegative")
    return float(value)


def aggregate(scores: dict[str, float], weights: dict[str, float]) -> float | None:
    if not weights or any(
        not isinstance(w, (int, float))
        or isinstance(w, bool)
        or not math.isfinite(w)
        or w < 0
        for w in weights.values()
    ):
        raise ValueError("Weights must be finite, nonnegative, and nonempty")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
        raise ValueError("Weights must sum to one")
    active = {key: weight for key, weight in weights.items() if weight > 0}
    if any(key not in scores for key in active):
        return None
    return 100 * math.exp(
        sum(
            weight * math.log(positive(scores[key]) / 100)
            for key, weight in active.items()
        )
    )


def score_build(
    build: dict, profile: str = "balanced_compute", weights: dict | None = None
) -> dict:
    weights = dict(PROFILES[profile] if weights is None else weights)
    scores, errors, warnings = {}, {}, []
    for metric, measurement in build.get("metrics", {}).items():
        try:
            if (
                metric in DIRECTIONS
                and measurement.get("higher_is_better") is not DIRECTIONS[metric]
            ):
                raise ValueError(f"Incorrect score direction for {metric}")
            scores[metric] = relative_score(measurement)
            if measurement.get("input_warnings"):
                warnings.append(f"{metric}: {measurement['input_warnings']}")
            if measurement.get("status") == "DEMO":
                warnings.append(
                    f"{metric}: illustrative input, not an actual PC measurement"
                )
        except (KeyError, TypeError, ValueError) as exc:
            errors[metric] = str(exc)
    utility = aggregate(scores, weights)
    failed, unknown = [], []
    for key in COMPATIBILITY:
        value = build.get("compatibility", {}).get(key)
        if value is False:
            failed.append(key)
        elif value is not True:
            unknown.append(key)
    for key in CAPACITIES:
        try:
            available = capacity(build.get("available", {}).get(key))
            required = capacity(build.get("required", {}).get(key))
            if available < required:
                failed.append(f"capacity:{key}")
        except (TypeError, ValueError):
            unknown.append(f"capacity:{key}")
    status = (
        "INFEASIBLE"
        if failed
        else "UNVERIFIED_CONSTRAINTS"
        if unknown
        else "INSUFFICIENT_PERFORMANCE_DATA"
        if utility is None
        else "EXPERIMENTAL_SCORE"
    )
    reference_sets = {
        build.get("metrics", {}).get(m, {}).get("reference_set_id")
        for m, weight in weights.items()
        if weight > 0
    }
    if status == "EXPERIMENTAL_SCORE" and (
        None in reference_sets or len(reference_sets) != 1
    ):
        status = "INCONSISTENT_REFERENCE_SET"
    if profile == "full_components_experimental":
        warnings.append(
            "RAM and SSD scores have limited validation and incomplete host/hardware features."
        )
    return {
        "score_version": SCORE_VERSION,
        "profile": profile,
        "weights": weights,
        "status": status,
        "total_performance_score": utility if status == "EXPERIMENTAL_SCORE" else None,
        "metric_scores": scores,
        "component_scores": {
            name: aggregate(scores, part_weights)
            for name, part_weights in PARTS.items()
        },
        "failed_constraints": failed,
        "unverified_constraints": unknown,
        "missing_weighted_metrics": [
            m for m, w in weights.items() if w > 0 and m not in scores
        ],
        "metric_errors": errors,
        "warnings": warnings,
        "interpretation": "100 = fixed reference basket; recommendation utility, not measured whole-PC speed. Weights are explicit preferences, not learned workload fractions. No calibrated uncertainty interval.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=list(PROFILES), default="balanced_compute")
    parser.add_argument(
        "--weights", type=Path, help="Optional JSON metric-to-weight mapping"
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Output must not overwrite input")
    weights = json.loads(args.weights.read_text()) if args.weights else None
    result = score_build(json.loads(args.input.read_text()), args.profile, weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
