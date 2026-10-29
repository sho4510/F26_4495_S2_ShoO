"""Small CatBoost inference runtime independent of the training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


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


def predict_rows(directory: Path, inputs: pd.DataFrame) -> pd.DataFrame:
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
    return frame
