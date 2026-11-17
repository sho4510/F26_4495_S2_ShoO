# Official STREAM results

This directory contains the public STREAM benchmark result table downloaded
from the University of Virginia STREAM site on 2026-11-04.

- Source page: <https://www.cs.virginia.edu/stream/>
- Data: <https://www.cs.virginia.edu/stream/FTP/Tables/stream.csv>
- Field description: <https://www.cs.virginia.edu/stream/FTP/Tables/db.README>
- Integrity and download metadata: `manifest.json`

The table contains complete-system memory-bandwidth results. It does not provide
enough retail DIMM identity, memory timings, motherboard, channel topology and
host details to train the existing DIMM-level predictor safely. The pipeline
therefore inventories it as an external memory-bandwidth reference instead of
mixing its target with PassMark RAM scores.

The OpenBenchmarking RAMspeed and STREAM Dynamic records already present in the
Zenodo snapshot are processed separately by
`Implementation/src/process/catboost_datasets.py`. Their raw scores remain
separate prediction targets.
