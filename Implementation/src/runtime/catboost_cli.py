"""Predict native component targets and attach matching, fixed reference values."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from Implementation.src.runtime.model_inference import predict_rows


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
