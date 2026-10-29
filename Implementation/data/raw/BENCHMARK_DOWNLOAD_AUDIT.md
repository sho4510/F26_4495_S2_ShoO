# Benchmark download audit

Downloaded and inspected on 2026-10-26.

## OpenBenchmarking snapshot on Zenodo

- Source: https://doi.org/10.5281/zenodo.5535465
- Local directory: `openbenchmarking_zenodo_5535465/`
- `data.zip` MD5: `1dac7a74230402284bbddc4db30d903e`
- `merge.csv` MD5: `bfdc1095dde45cabc5278fa281182251`
- Extracted content: 394 suite CSV files and 1,455 hardware directories.
- `merge.csv`: 29,032 rows, 394 suites, and 2,786 unique hardware descriptions.
- Important limitation: rows are aggregated by hardware description and suite. They are not complete per-run PC configurations. The published Zenodo record has no explicit license value in its Rights field, so use this snapshot for internal evaluation only until reuse rights are clarified.

## SPEC CPU 2017 sample

- Source page: https://www.spec.org/cpu2017/results/res2026q4/
- Local file: `spec_cpu2017_sample/cpu2017-20261005-51949.csv`
- SHA-256: `54ec7eebfe05a628f8133dcc9588eed6e8985dd1d960d43b757780d96b5d45b6`
- Sample system: ASUS RS720A-E13-RS8U with AMD EPYC 9965, 768 GB memory, and a 3.2 TB NVMe SSD.
- Important limitation: this is one CPU-focused server result, stored as a multi-section report rather than a training-ready rectangular table. Public use is subject to the SPEC Fair Use Rules.

## SPECworkstation 4

- Source: https://www.spec.org/gwpg/wpc.data/specworkstation4_summary.html
- Local directory: `specworkstation4/`
- Files: raw summary HTML, a normalized summary CSV, and one detailed sample result.
- `specworkstation4_summary.csv`: 22 systems, 17 unique CPU strings, 18 unique graphics-device strings, and 16 published configuration/score fields plus the result URL.
- Published submitters in this snapshot: Dell Technologies, HP, and Lenovo.
- The detailed sample confirms that a result can include RAM size/speed, CPU, all GPUs, display, storage, OS, and 23 workload scores.
- Important limitation: 22 systems are useful as an external validation set but far too few for training a general whole-PC predictor. Public use is subject to the SPEC Fair Use Rules.

## MLPerf Inference v6.1

- Source: https://github.com/mlcommons/inference_results_v6.1
- Local directory: `mlperf_inference_v6_1/`
- Files: `summary.xlsx`, `summary.csv`, and `LICENSE.md`.
- `summary.csv` SHA-256: `87980a2dfba85139ca806b63634305bcbc4ad6803bf2d520351e022ba905065a`
- `summary.xlsx` SHA-256: `226adca4c8cf18b64d56d8fe27ead58b86933dcb157a3d3f55bb9ff5bd164972`
- `summary.csv`: 492 result rows and 31 columns.
- Includes CPU model/count, accelerator model/count, framework, operating system, model, scenario, result, units, availability, and power metadata.
- Repository license: Apache License 2.0.
- Important limitation: results target AI inference on datacenter and edge systems. Multiple rows can represent the same physical system across models and scenarios, so evaluation must split by system/platform to prevent leakage.

## Authenticated services checked

- Geekbench Browser batch endpoint without a key: HTTP 401. No `GEEKBENCH_API_KEY` was present in the environment.
- UL Benchmarks `/estimate` endpoint without a contract key and secret: HTTP 403.
- Live OpenBenchmarking result page from this environment: HTTP 403 from a Cloudflare challenge. The static 2021 Zenodo snapshot remains available.
- 3DMark/PCMark: no public bulk results API was found. The UL retail `/estimate` API is the authenticated commercial API checked above.
- PassMark: the documented API key associates uploads with a user's account; it is not documented as a public bulk-download API.
- No protected data was downloaded from any service.

## Current recommendation

1. Use MLPerf only for a separate AI-inference objective.
2. Use SPEC CPU results only for CPU/workstation validation and keep benchmark generations separate.
3. Treat the 2021 Zenodo OpenBenchmarking snapshot as exploratory aggregate data, not a whole-PC ground-truth dataset.
4. Request Geekbench API access before ingestion.
5. Evaluate the UL trial API as a commercial baseline/service; do not scrape or use its outputs for model training unless the contract explicitly permits it.
