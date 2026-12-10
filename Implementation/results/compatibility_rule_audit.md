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
- socket spelling normalization (`LGA 1700` vs `LGA1700`);
- combined memory labels (`DDR4/DDR5`);
- partial CPU support lists and explicit unsupported-CPU lists;
- conservative PSU calculations when CPU/GPU power evidence is incomplete.

## Results

- 76 saved pools were scanned;
- 16,862 listing records were inspected;
- 230 malformed listing records were detected in the historical snapshots;
- all 230 were removed by `prepare_candidates()` before combination generation;
- 0 retained candidates still triggered a candidate-identity rule;
- 37,000 retained candidate combinations were sampled for cross-listing title
  contradictions; the verifier detected and rejected 5,446 explicit mismatches
  (DDR generation or socket) before they could be recommended;
- 7,400 complete sampled builds produced 0 candidate-identity failures after
  the pair rules were applied;
- full project test suite: 64 passed, 1 warning;
- targeted compatibility tests: 8 passed;
- Python compilation and `git diff --check`: passed.

Additional targeted checks confirmed that a partial CPU allowlist returns
`UNKNOWN`, an explicit unsupported-CPU entry returns `INCOMPATIBLE`, a zero
memory-slot limit fails a populated RAM module, and a GPU-only recommended PSU
value does not pass when CPU power is missing. Optional RAM form-factor/speed
and SSD form-factor checks also reject an SODIMM or over-speed module when a
board only documents desktop DIMM support and a lower maximum speed; combined
`M.2 NVMe / SATA` labels are normalized without a false failure.

The malformed records were not silently repaired. They remain excluded until a
matching product page or trusted specification source provides consistent
fields. Missing fields are still reported as `UNVERIFIED`; this audit does not
claim that an unknown socket, clearance, or connector is safe.

