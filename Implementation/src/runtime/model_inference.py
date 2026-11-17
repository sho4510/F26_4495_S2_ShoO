"""Load CatBoost artifacts, predict component metrics, and evaluate PC builds."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from Implementation.src.scorer.component_scoring import (
    PROFILES,
    WEIGHT_POLICY,
    score_build,
)

SELECTION = {
    "cpu_cinebench_r23_singleScore": (
        "cpu_single",
        "Cinebench R23 single-thread prediction.",
    ),
    "cpu_cinebench_r23_multiScore": (
        "cpu_multi",
        "Cinebench R23 multi-thread prediction.",
    ),
    "blender_cpu_samples_per_minute": (
        "cpu_render",
        "CPU Cycles rendering prediction for a matching Blender context.",
    ),
    "blender_gpu_samples_per_minute": (
        "gpu_render",
        "GPU Cycles rendering prediction for a matching Blender context.",
    ),
    "gpu_geekbench_2022": (
        "gpu_compute",
        "Geekbench 5 GPU compute prediction by backend.",
    ),
    "ram_latency": ("ram_latency", "Experimental memory latency prediction."),
    "ram_readUncached": ("ram_read", "Experimental memory read prediction."),
    "ram_write": ("ram_write", "Experimental memory write prediction."),
    "storage_ssd_diskmark": ("ssd_diskmark", "SSD Disk Mark prediction."),
    "storage_hdd_diskmark": ("hdd_diskmark", "HDD Disk Mark prediction."),
}


class RuntimeEncoder:
    def __init__(self, saved: dict):
        self.numeric = saved["numeric"]
        self.categorical = saved["categorical"]
        self.statistics = saved["statistics"]
        self.vocab = saved["vocab"]

    def transform_numbers(self, frame: pd.DataFrame) -> np.ndarray:
        columns = []
        for name in self.numeric:
            raw = pd.to_numeric(frame[name], errors="coerce").to_numpy(float)
            missing = ~np.isfinite(raw)
            values = np.log1p(np.maximum(raw, 0))
            statistic = self.statistics[name]
            values = np.where(missing, statistic["median"], values)
            columns.extend(
                [
                    (values - statistic["mean"]) / statistic["std"],
                    missing.astype(float),
                ]
            )
        return np.column_stack(columns).astype("float32")


def feature_frame(encoder: RuntimeEncoder, frame: pd.DataFrame) -> pd.DataFrame:
    names = [
        part
        for column in encoder.numeric
        for part in (f"{column}_log_scaled", f"{column}_missing")
    ]
    output = pd.DataFrame(encoder.transform_numbers(frame), columns=names)
    for column in encoder.categorical:
        output[column] = frame[column].astype(str).to_numpy()
    return output


def load_uncertainty(directory: Path) -> dict | None:
    path = directory / "uncertainty.json"
    if not path.is_file():
        return None
    artifact = json.loads(path.read_text())
    digest = hashlib.sha256((directory / "catboost.cbm").read_bytes()).hexdigest()
    if artifact.get("model_sha256") != digest:
        raise ValueError(f"Uncertainty artifact does not match model: {directory}")
    return artifact


def _interval_section(artifact: dict, row: pd.Series) -> tuple[dict, str]:
    for context in artifact.get("contexts", []):
        if all(str(row.get(key)) == value for key, value in context["conditions"].items()):
            return context, "context"
    return artifact["global"], "global"


def predict_rows(
    directory: Path,
    inputs: pd.DataFrame,
    uncertainty: dict | None = None,
) -> pd.DataFrame:
    info = json.loads((directory / "model_info.json").read_text())
    encoder = RuntimeEncoder(json.loads((directory / "encoder.json").read_text()))
    references = json.loads((directory / "references.json").read_text())
    frame = inputs.copy()
    for column in encoder.numeric:
        frame[column] = (
            pd.to_numeric(frame[column], errors="coerce") if column in frame else np.nan
        )
        frame[column] = frame[column].replace([np.inf, -np.inf], np.nan)
    for column in encoder.categorical:
        if column not in frame:
            vocabulary = encoder.vocab[column]
            if len(vocabulary) != 1:
                raise ValueError(f"Specify categorical condition/feature: {column}")
            frame[column] = next(iter(vocabulary))
        frame[column] = frame[column].fillna("unknown").astype(str)

    reference_map = {
        tuple(str(row[column]) for column in references["conditions"]): row["reference"]
        for row in references["rows"]
    }
    keys = [
        tuple(str(row[column]) for column in references["conditions"])
        for _, row in frame.iterrows()
    ]
    frame["reference"] = [reference_map.get(key, np.nan) for key in keys]
    supported = frame.reference.notna()
    evidence = frame[encoder.numeric].notna().any(axis=1)
    valid = supported & evidence
    frame["value"] = np.nan
    if valid.any():
        model = CatBoostRegressor()
        model.load_model(str(directory / "catboost.cbm"))
        predicted_log = model.predict(feature_frame(encoder, frame.loc[valid]))
        frame.loc[valid, "value"] = np.exp(np.clip(predicted_log, -20, 30))
    frame["status"] = np.where(
        ~supported,
        "UNSUPPORTED_BENCHMARK_CONDITION",
        np.where(~evidence, "NO_NUMERIC_HARDWARE_EVIDENCE", "EXPERIMENTAL_PREDICTION"),
    )
    frame["context_signature"] = [json.dumps(key) for key in keys]
    frame["reference_context_signature"] = frame.context_signature
    frame["metric"] = info["metric"]
    frame["task"] = info["task"]
    frame["unit"] = info["unit"]
    frame["higher_is_better"] = info["higher_is_better"]
    frame["reference_id"] = str(directory.resolve())
    frame["reference_set_id"] = f"{directory.parent.parent.name}:{directory.name}"
    frame["input_warnings"] = [
        "|".join(
            [
                f"unseen_category:{column}"
                for column in encoder.categorical
                if row[column] not in encoder.vocab[column]
            ]
            + [
                f"outside_training_range:{column}"
                for column in encoder.numeric
                if pd.notna(row[column])
                and not info["numeric_ranges"][column]["min"]
                <= row[column]
                <= info["numeric_ranges"][column]["max"]
            ]
            + (
                ["target_unit_unverified"]
                if info["unit"] == "source_native_unverified"
                else []
            )
        )
        for _, row in frame.iterrows()
    ]
    uncertainty = uncertainty if uncertainty is not None else load_uncertainty(directory)
    for column in (
        "lower_90",
        "upper_90",
        "conservative_lower_90",
        "conservative_upper_90",
        "uncertainty_audit_coverage",
        "conservative_audit_coverage",
    ):
        frame[column] = np.nan
    frame["uncertainty_status"] = "UNAVAILABLE"
    frame["uncertainty_scope"] = None
    frame["uncertainty_confidence"] = np.nan
    frame["uncertainty_calibration_groups"] = np.nan
    if uncertainty is not None:
        for index, row in frame.loc[valid].iterrows():
            selected, scope = _interval_section(uncertainty, row)
            practical = selected["row"]
            conservative = selected["hardware_all_contexts"]
            value = float(row["value"])
            frame.at[index, "lower_90"] = value * practical["lower_factor"]
            frame.at[index, "upper_90"] = value * practical["upper_factor"]
            frame.at[index, "conservative_lower_90"] = (
                value * conservative["lower_factor"]
            )
            frame.at[index, "conservative_upper_90"] = (
                value * conservative["upper_factor"]
            )
            frame.at[index, "uncertainty_audit_coverage"] = practical[
                "audit_coverage"
            ]
            frame.at[index, "conservative_audit_coverage"] = conservative[
                "audit_coverage"
            ]
            frame.at[index, "uncertainty_status"] = uncertainty["status"]
            frame.at[index, "uncertainty_scope"] = scope
            frame.at[index, "uncertainty_confidence"] = uncertainty["confidence"]
            frame.at[index, "uncertainty_calibration_groups"] = practical[
                "calibration_groups"
            ]
    return frame


IMPLEMENTATION = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = IMPLEMENTATION / "src/model/weights/catboost_components"
DEFAULT_VARIANT = "production"
DEFAULT_PREPARED = (
    IMPLEMENTATION
    / "results/experiments/validation/component_validation_20261026/prepared_tasks"
)
METRIC_COMPONENT = {
    metric: "CPU"
    if metric.startswith("cpu_")
    else "GPU"
    if metric.startswith("gpu_")
    else "RAM"
    if metric.startswith("ram_")
    else "SSD"
    if metric.startswith("ssd_")
    else "HDD"
    for metric, _ in SELECTION.values()
}
PROFILE_LABELS = {
    "balanced_compute": "CPU + GPU compute",
    "cpu_compute": "CPU processing",
    "cpu_render": "CPU rendering",
    "gpu_render": "GPU rendering",
    "full_components_experimental": "All components · experimental",
}
FIELD_LABELS = {
    "cores": ("CPU cores", "count"),
    "threads": ("CPU threads", "count"),
    "base_mhz": ("Base clock", "MHz"),
    "boost_mhz": ("Boost clock", "MHz"),
    "cache_l2_kb": ("L2 cache", "KB"),
    "cache_l3_kb": ("L3 cache", "KB"),
    "cache_unspecified_kb": ("Other reported cache", "KB"),
    "tdp_w": ("Reported TDP", "W"),
    "process_nm": ("Process node", "nm"),
    "benchmark_threads": ("Rendering threads", "count"),
    "fp32_tflops": ("FP32 throughput", "TFLOPS"),
    "bandwidth_gbs": ("Memory bandwidth", "GB/s"),
    "vram_gb": ("VRAM capacity", "GB"),
    "shaders": ("Shader cores", "count"),
    "rt_cores": ("RT cores", "count"),
    "tensor_cores": ("Tensor cores", "count"),
    "gpu_clock_mhz": ("GPU clock", "MHz"),
    "capacity_gb": ("Memory capacity", "GB"),
    "explicit_rate_mt_s": ("Advertised transfer rate", "MT/s"),
    "capacity_reported": ("Reported drive capacity", "GB"),
    "explicit_pcie_generation": ("PCIe generation", "generation"),
    "vendor": ("Manufacturer", "text"),
    "segment": ("Platform", "text"),
    "generation": ("Memory generation", "text"),
    "interface_hint": ("Drive interface", "text"),
}


class ComponentPredictor:
    def __init__(
        self, bundle: Path = DEFAULT_BUNDLE, variant: str = DEFAULT_VARIANT
    ):
        if not variant or Path(variant).name != variant:
            raise ValueError("Model variant must be one directory name")
        self.bundle, self.variant = bundle.resolve(), variant
        self.models = {}
        seeds = set()
        self.schema: dict[str, dict] = {
            part: {} for part in ("CPU", "GPU", "RAM", "SSD", "HDD")
        }
        for task, (metric, reason) in SELECTION.items():
            directory = self.bundle / task / self.variant
            for filename in (
                "catboost.cbm",
                "encoder.json",
                "model_info.json",
                "references.json",
            ):
                if not (directory / filename).is_file():
                    raise FileNotFoundError(
                        f"Model artifact missing: {task}/{filename}"
                    )
            info = json.loads((directory / "model_info.json").read_text())
            seeds.add(info["seed"])
            encoder = json.loads((directory / "encoder.json").read_text())
            references = json.loads((directory / "references.json").read_text())
            uncertainty = load_uncertainty(directory)
            self.models[metric] = {
                "task": task,
                "directory": directory,
                "info": info,
                "encoder": encoder,
                "references": references,
                "uncertainty": uncertainty,
                "reason": reason,
            }
            component = METRIC_COMPONENT[metric]
            for name in encoder["numeric"]:
                label, unit = FIELD_LABELS.get(name, (name, ""))
                self.schema[component][name] = {
                    "name": name,
                    "label": label,
                    "unit": unit,
                    "type": "number",
                }
            for name in encoder["categorical"]:
                if name in ("context", "os"):
                    continue
                label, unit = FIELD_LABELS.get(name, (name, ""))
                options = (
                    sorted(encoder["vocab"][name])
                    if name in ("segment", "generation", "interface_hint")
                    else []
                )
                self.schema[component][name] = {
                    "name": name,
                    "label": label,
                    "unit": unit,
                    "type": "select" if options else "text",
                    "options": options,
                }
        if len(seeds) != 1:
            raise ValueError("All deployed component models must use one training seed")
        self.seed = next(iter(seeds))
        self.results = pd.read_csv(self.bundle / "results_by_part.csv").to_dict(
            "records"
        )
        self._cached_predict = lru_cache(maxsize=256)(self._predict)

    def _predict(self, metric: str, encoded_input: str) -> str:
        model = self.models[metric]
        result = predict_rows(
            model["directory"],
            pd.DataFrame([json.loads(encoded_input)]),
            model["uncertainty"],
        )
        item = json.loads(result.to_json(orient="records"))[0]
        if item.get("lower_90") is not None:
            item["uncertainty"] = {
                "status": item["uncertainty_status"],
                "confidence": item["uncertainty_confidence"],
                "scope": item["uncertainty_scope"],
                "lower": item["lower_90"],
                "point": item["value"],
                "upper": item["upper_90"],
                "audit_coverage": item["uncertainty_audit_coverage"],
                "calibration_groups": item["uncertainty_calibration_groups"],
                "conservative_lower": item["conservative_lower_90"],
                "conservative_upper": item["conservative_upper_90"],
                "conservative_audit_coverage": item[
                    "conservative_audit_coverage"
                ],
            }
        item["reference_id"] = (
            f"{self.bundle.name}/{model['task']}/{self.variant}"
        )
        return json.dumps(item, allow_nan=False)

    def evaluate(self, build: dict, profile: str) -> dict:
        measured = {}
        for metric in self.models:
            features = build.get("features", {}).get(METRIC_COMPONENT[metric])
            if not features:
                continue
            row = {**features, **build.get("conditions", {}).get(metric, {})}
            try:
                measured[metric] = json.loads(
                    self._cached_predict(
                        metric, json.dumps(row, sort_keys=True, allow_nan=False)
                    )
                )
            except ValueError as exc:
                measured[metric] = {"status": "UNAVAILABLE", "reason": str(exc)}
        result = score_build({**build, "metrics": measured}, profile)
        result["component_predictions"] = measured
        result["example_only"] = bool(build.get("example_only", False))
        result["model_release"] = self.bundle.name
        result["model_seed"] = self.seed
        result["quality_evidence"] = self.results
        result["price_totals"] = self.price_totals(build.get("selections", {}))
        return result

    @staticmethod
    def price_totals(selections: dict) -> list[dict]:
        currencies = {}
        for part, selected in selections.items():
            if selected.get("price") is None or not selected.get("currency"):
                continue
            record = currencies.setdefault(
                selected["currency"],
                {"currency": selected["currency"], "amount": 0, "components": []},
            )
            record["amount"] = round(record["amount"] + selected["price"], 2)
            record["components"].append(part)
        return list(currencies.values())

    def example(self) -> dict:
        return json.loads(
            (
                self.bundle / "examples/build_features_with_render_conditions.json"
            ).read_text()
        )

    def metadata(self) -> dict:
        conditions = {}
        for metric in ("gpu_compute", "cpu_render", "gpu_render"):
            rows = []
            for record in self.models[metric]["references"]["rows"]:
                context = record["context"]
                tokens = context.split("|")
                label = (
                    " · ".join([*tokens[:3], record["os"]])
                    if "os" in record
                    else context
                )
                rows.append(
                    {
                        "context": context,
                        **({"os": record["os"]} if "os" in record else {}),
                        "label": label,
                    }
                )
            conditions[metric] = rows
        return {
            "release": self.bundle.name,
            "variant": self.variant,
            "seed": self.seed,
            "model_count": len(self.models),
            "profiles": [
                {"id": key, "label": PROFILE_LABELS[key], "weights": weights}
                for key, weights in PROFILES.items()
            ],
            "weight_policy": WEIGHT_POLICY,
            "fields": {
                part: list(fields.values()) for part, fields in self.schema.items()
            },
            "conditions": conditions,
            "quality_evidence": self.results,
            "uncertainty": {
                metric: {
                    "status": model["uncertainty"]["status"],
                    "confidence": model["uncertainty"]["confidence"],
                    "calibration_groups": model["uncertainty"]["global"]["row"][
                        "calibration_groups"
                    ],
                    "audit_coverage": model["uncertainty"]["global"]["row"][
                        "audit_coverage"
                    ],
                }
                for metric, model in self.models.items()
                if model["uncertainty"] is not None
            },
            "score_note": "100 is the fixed reference basket. This is a recommendation score, not measured whole-PC speed. Compatibility must be checked separately.",
        }


def evaluate_build(bundle: Path, seed: int, build: dict, profile: str) -> dict:
    """Evaluate one explicit PC build through the shared production runtime."""
    return ComponentPredictor(bundle=bundle, variant=f"seed_{seed}").evaluate(
        build, profile
    )
