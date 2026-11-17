# OpenBenchmarking RAMspeed exploratory model

This experiment trains a separate CatBoost target for the OpenBenchmarking
RAMspeed 2021 snapshot. It does not merge RAMspeed values with PassMark RAM
read/write/latency targets.

Five deterministic seeds use disjoint hardware/configuration groups for 64%
Train, 16% Calibration and 20% Test partitions. A fixed predeclared CatBoost
configuration is used, so Calibration and Test labels do not select model
settings.

| Result | Five-seed value |
|---|---:|
| Unknown-configuration Test MAPE | 15.74% mean (13.17–18.68%) |
| Median row interval | prediction × 0.674–1.483 |
| Mean row coverage | 88.54% (69.23–100%) |
| Median all-context hardware interval | prediction × 0.669–1.494 |
| Mean all-context hardware coverage | 85.68% (60–100%) |
| Minimum Calibration groups in a seed | 10 |

The average error is promising, but the Calibration set is too small: coverage
changes sharply between seeds and does not establish a reliable 90% interval.
The model is therefore research-only and is not registered in the production
API or included in the RAM component score.

The source lacks CPU, motherboard, channel population, timings and exact test
profile version. Those fields should be collected before promoting this target.
