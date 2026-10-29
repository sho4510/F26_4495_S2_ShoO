"""Predict from a saved Transformer and explicit component feature columns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Implementation.src.model.component_transformer_model import (
    ModelConfig,
    PerformanceModel,
)
from Implementation.src.train.transformer_catboost_comparison import (
    FeatureEncoder,
    predict,
    tensors,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Output must not overwrite input")
    info = json.loads((args.run_dir / "model_info.json").read_text())
    saved = json.loads((args.run_dir / "encoder.json").read_text())
    encoder = FeatureEncoder()
    encoder.numeric = saved["numeric"]
    encoder.categorical = saved["categorical"]
    encoder.statistics = saved["statistics"]
    encoder.vocab = saved["vocab"]
    frame = pd.read_csv(args.input)
    for col in encoder.numeric:
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in encoder.categorical:
        if col not in frame:
            vocabulary = encoder.vocab[col]
            if len(vocabulary) == 1:
                frame[col] = next(iter(vocabulary))
            else:
                raise ValueError(f"Input is missing categorical column {col}")
        frame[col] = frame[col].fillna("unknown").astype(str)
    supported = frame.context.isin(encoder.vocab["context"])
    evidence = frame[encoder.numeric].notna().any(axis=1)
    valid = supported & evidence
    model = PerformanceModel(ModelConfig(**info["model_config"]))
    model.load_state_dict(
        torch.load(
            args.run_dir / "transformer.pt", map_location="cpu", weights_only=True
        )
    )
    torch.set_num_threads(4)
    values = np.full(len(frame), np.nan)
    if valid.any():
        values[valid] = predict(
            model,
            tensors(encoder, frame.loc[valid], torch.device("cpu")),
            info["target_log_mean"],
            info["target_log_scale"],
            512,
        )
    frame["prediction"] = values
    frame["prediction_unit"] = info["unit"]
    frame["status"] = np.where(
        ~supported,
        "UNSUPPORTED_BENCHMARK_CONTEXT",
        np.where(~evidence, "NO_NUMERIC_HARDWARE_EVIDENCE", "EXPERIMENTAL_PREDICTION"),
    )
    frame["unseen_hardware_categories"] = [
        "|".join(
            c
            for c in encoder.categorical
            if c != "context" and row[c] not in encoder.vocab[c]
        )
        for _, row in frame.iterrows()
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Saved {int(valid.sum())}/{len(frame)} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
