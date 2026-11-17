# Additional memory evaluation tables

These normalized tables were extracted from the existing OpenBenchmarking
Zenodo snapshot by `openbenchmarking_memory_tasks()` in
`Implementation/src/process/catboost_datasets.py`.

| Target | Rows | Hardware/configuration groups | Status |
|---|---:|---:|---|
| OpenBenchmarking RAMspeed | 99 | 80 | Exploratory separate model evaluated; not production-ready |
| OpenBenchmarking STREAM Dynamic | 11 | 10 | Too small for a reliable three-way hardware holdout |

The source descriptions expose module count, module capacity, DDR generation
and nominal transfer rate. CPU, motherboard, populated channels, timings and
the exact test-profile version are unavailable. These scores must not be
averaged directly with PassMark RAM scores.

The five-seed Train/Calibration/Test result for RAMspeed is stored in
`Implementation/results/uncertainty/ram_openbenchmarking_conformal_20261104/`.
