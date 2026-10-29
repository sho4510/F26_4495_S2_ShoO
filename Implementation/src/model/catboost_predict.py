"""Predict native component targets and attach matching, fixed reference values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from Implementation.src.train.catboost_train import (
    feature_frame,
    load_encoder,
    predictions,
)


def predict_rows(directory: Path, inputs: pd.DataFrame) -> pd.DataFrame:
    info = json.loads((directory / "model_info.json").read_text())
    encoder = load_encoder(json.loads((directory / "encoder.json").read_text()))
    references = json.loads((directory / "references.json").read_text())
    frame = inputs.copy()
    for col in encoder.numeric:
        frame[col] = (
            pd.to_numeric(frame[col], errors="coerce") if col in frame else np.nan
        )
        frame[col] = frame[col].replace([np.inf, -np.inf], np.nan)
    for col in encoder.categorical:
        if col not in frame:
            vocabulary = encoder.vocab[col]
            if len(vocabulary) != 1:
                raise ValueError(f"Specify categorical condition/feature: {col}")
            frame[col] = next(iter(vocabulary))
        frame[col] = frame[col].fillna("unknown").astype(str)
    ref_map = {
        tuple(str(row[col]) for col in references["conditions"]): row["reference"]
        for row in references["rows"]
    }
    keys = [
        tuple(str(row[col]) for col in references["conditions"])
        for _, row in frame.iterrows()
    ]
    frame["reference"] = [ref_map.get(key, np.nan) for key in keys]
    supported = frame.reference.notna()
    evidence = frame[encoder.numeric].notna().any(axis=1)
    valid = supported & evidence
    frame["value"] = np.nan
    if valid.any():
        model = CatBoostRegressor()
        model.load_model(str(directory / "catboost.cbm"))
        frame.loc[valid, "value"] = predictions(
            model, feature_frame(encoder, frame.loc[valid])
        )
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
                f"unseen_category:{c}"
                for c in encoder.categorical
                if row[c] not in encoder.vocab[c]
            ]
            + [
                f"outside_training_range:{c}"
                for c in encoder.numeric
                if pd.notna(row[c])
                and not info["numeric_ranges"][c]["min"]
                <= row[c]
                <= info["numeric_ranges"][c]["max"]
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Output must not replace input")
    result = predict_rows(args.run_dir, pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(
        f"Saved {result.value.notna().sum()}/{len(result)} predictions: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
