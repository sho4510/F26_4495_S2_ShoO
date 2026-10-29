"""catboost-based pc performance prediction model"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from Implementation.src.model.catboost_registry import SELECTION
from Implementation.src.model.catboost_runtime import predict_rows
from Implementation.src.model.component_scoring import PROFILES, score_build

IMPLEMENTATION = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = IMPLEMENTATION / "results/production/catboost_components_20261026"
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
    def __init__(self, bundle: Path = DEFAULT_BUNDLE, seed: int = 20261026):
        self.bundle, self.seed = bundle.resolve(), seed
        self.models = {}
        self.schema: dict[str, dict] = {
            part: {} for part in ("CPU", "GPU", "RAM", "SSD", "HDD")
        }
        for task, (metric, reason) in SELECTION.items():
            directory = self.bundle / task / f"seed_{seed}"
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
            encoder = json.loads((directory / "encoder.json").read_text())
            references = json.loads((directory / "references.json").read_text())
            self.models[metric] = {
                "task": task,
                "directory": directory,
                "info": info,
                "encoder": encoder,
                "references": references,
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
        self.results = pd.read_csv(self.bundle / "results_by_part.csv").to_dict(
            "records"
        )
        self._cached_predict = lru_cache(maxsize=256)(self._predict)

    def _predict(self, metric: str, encoded_input: str) -> str:
        model = self.models[metric]
        result = predict_rows(
            model["directory"], pd.DataFrame([json.loads(encoded_input)])
        )
        item = json.loads(result.to_json(orient="records"))[0]
        item["reference_id"] = f"{self.bundle.name}/{model['task']}/seed_{self.seed}"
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
            "seed": self.seed,
            "model_count": len(self.models),
            "profiles": [
                {"id": key, "label": PROFILE_LABELS[key], "weights": weights}
                for key, weights in PROFILES.items()
            ],
            "fields": {
                part: list(fields.values()) for part, fields in self.schema.items()
            },
            "conditions": conditions,
            "quality_evidence": self.results,
            "score_note": "100 is the fixed reference basket. This is a recommendation score, not measured whole-PC speed. Compatibility must be checked separately.",
        }
