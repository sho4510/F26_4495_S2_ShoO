# Data directory

- `raw/blender/` is the retained canonical Blender Open Data download. Keep it only
  when full dataset reconstruction or retraining must remain possible.
- `processed/components_20261027/` contains the current component training tables,
  including the Blender CPU/GPU targets used to produce the CatBoost release.
- `raw/component_refresh/` and `raw/kaggle_additional/` contain the benchmark and
  specification source packages used by the component pipeline.
- `raw/stream_official/` contains the official STREAM complete-system result
  table and a source/hash manifest. It is an external RAM-bandwidth reference,
  not a DIMM-level training target.
- `processed/additional_memory_20261104/` contains separate OpenBenchmarking
  RAMspeed and STREAM Dynamic evaluation tables. Their native scores are not
  mixed with PassMark RAM targets.
- `collected/` contains small manually collected samples.
- `cache/` is disposable runtime cache data.

The duplicate Blender v3/v4 Transformer-specific processed tables and duplicate
refresh ZIP were removed. Runtime prediction does not read the canonical raw
Blender download; it is retained for reproducible retraining only.
