import numpy as np
import pandas as pd

from Implementation.src.process.catboost_datasets import Task
from Implementation.src.train.catboost_conformal import finite_sample_quantile
from Implementation.src.train.transformer_catboost_comparison import (
    partition,
    split_task,
)


def test_finite_sample_quantile_uses_conformal_order_statistic():
    scores = np.arange(1, 11, dtype=float)
    # ceil((10 + 1) * .9) = 10, so interpolation must not return 9.1.
    assert finite_sample_quantile(scores, 0.9) == 10


def test_hardware_partition_is_deterministic_and_seeded():
    first = partition("GPU", "geforce rtx 5090", 101)
    assert first == partition("GPU", "geforce rtx 5090", 101)
    assignments = {
        partition("GPU", f"gpu-{index}", 101) for index in range(200)
    }
    assert assignments == {"train", "validation", "test"}


def test_train_calibration_test_hardware_are_disjoint():
    frame = pd.DataFrame(
        {
            "group": [f"cpu-{index}" for index in range(200)],
            "context": "benchmark-v1",
            "feature": np.arange(200, dtype=float) + 1,
            "target": np.arange(200, dtype=float) + 2,
        }
    )
    task = Task(
        "synthetic",
        "CPU",
        "synthetic",
        "points",
        True,
        frame,
        ["feature"],
        ["context"],
    ).clean()
    splits, _ = split_task(task, 20261104)
    groups = {name: set(rows.group) for name, rows in splits.items()}
    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])
