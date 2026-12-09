# Compatibility rule audit

Date: 2026-12-09

The rule-based verifier was tested against the saved candidate-pool snapshots
under `Implementation/data/candidate_pools/`.

## Changes checked

- explicit RAM generation contradictions (`DDR5` title vs `DDR4` field);
- explicit SSD interface contradictions (`NVMe` title vs `SATA` field);
- explicit CPU, motherboard, and cooler socket contradictions;
- explicit PSU title wattage vs parsed wattage contradictions;
- the existing cross-part rules for socket, memory, PCIe, case fit, PSU, and
  cooling.

## Results

- 76 saved pools were scanned;
- 193 malformed listing records were detected in the historical snapshots;
- all 193 were removed by `prepare_candidates()` before combination generation;
- 0 retained candidates still triggered a candidate-identity rule;
- a bounded audit of 45,000 generated combinations found 0 combinations with
  a candidate-identity failure;
- compatibility tests: 8 passed;
- Python compilation and `git diff --check`: passed.

The malformed records were not silently repaired. They remain excluded until a
matching product page or trusted specification source provides consistent
fields. Missing fields are still reported as `UNVERIFIED`; this audit does not
claim that an unknown socket, clearance, or connector is safe.

