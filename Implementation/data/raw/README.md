# Raw data included for reproducibility

The committed raw sources are limited to datasets used by the current component
training pipeline. The Blender archive is kept compressed; do not commit the
approximately 1.9 GB extracted JSONL copy.

Source URLs, hashes, access notes, and limitations are recorded in
`BENCHMARK_DOWNLOAD_AUDIT.md`, the Kaggle `manifest.json`/`metadata.json` files,
and the Blender source README.

The `alanjo__gpu-benchmarks` source archive includes a GPU API-score table
that is byte-identical to the extracted copy under
`alanjo__gpu-scores-with-cuda-metal-opencl-vulkan/extracted/`. The source ZIP
and the copy used by the training pipeline are retained; the redundant
extracted copy under `alanjo__gpu-benchmarks` is omitted. That source's
manifest describes the original archive contents, not a guarantee that every
archive member is separately extracted in the repository.

SPEC, MLPerf, marketplace caches, and other investigated sources are not included
because they are not training inputs for the selected ten production models.
