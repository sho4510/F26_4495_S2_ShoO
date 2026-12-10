# Compatibility validator

`validator.py` applies deterministic rules to one structured PC build. It is
not a machine-learning model and does not infer specifications from product
names. Before a listing enters a combination, `validate_candidate()` also
rejects explicit contradictions between a listing title and parsed fields
(for example, a `DDR5` title with a `DDR4` field, or an `NVMe` title with a
`SATA` field). A title is never used as positive evidence.

The verifier is rule-based. `COMPATIBILITY_RULES` registers each rule with a
category and evaluator (for example `socket.cpu_motherboard`,
`memory.ram_type`, `case_fit.gpu_length`, and `psu.wattage`). The verifier
executes the registry, groups clauses by category, and returns the same
tri-state evidence format for every rule. To add a new check, add an evaluator
returning `RuleResult` and register a `CompatibilityRule`; the aggregation and
status logic do not need to be duplicated.

The rules canonicalize common socket labels (`LGA 1700` and `LGA1700`), expand
combined memory labels such as `DDR4/DDR5`, treat a partial CPU support list as
unknown rather than proof of exclusion, honor explicit unsupported-CPU lists,
and require CPU and GPU power evidence before accepting a PSU recommendation.
Zero physical limits are treated as real limits, so a nonzero part fails
instead of being silently treated as unknown.

When optional fields are available, the verifier also checks RAM form factor
and supported speed, SSD form factor, and combined storage labels such as
`M.2 NVMe / SATA`. Missing optional fields do not create an artificial failure;
one-sided evidence becomes `UNKNOWN`. Parsed GPU widths above eight slots are
treated as malformed source data and rejected unless the source is corrected.

The validator returns:

- `COMPATIBLE`: every required check passed;
- `INCOMPATIBLE`: at least one explicit rule failed; or
- `UNVERIFIED`: no explicit mismatch was found, but required data is missing.

Only `COMPATIBLE` builds return `ready_for_ea: true`. The `compatibility`
mapping uses the same `socket`, `memory`, `pcie`, `case_fit`, `psu`, and
`cooling` keys expected by `scorer/component_scoring.py`.

Candidate-level contradictions are reported in `candidate_quality` and
`candidate_failures`. The NSGA-II preparation step excludes those listings,
so a malformed product record cannot be paired with otherwise compatible
parts and appear as a recommendation.

`UNKNOWN` means that the rule could not be evaluated because a required
specification is missing. It is not converted to `PASS`; this prevents EA from
presenting an unverified build as a confirmed compatible configuration.

Before combinations are scored, `validate_candidate()` rejects a single
listing whose title conflicts with its parsed fields (for example, `NVMe` in a
title but `SATA` in the structured interface). During combination evaluation,
`validate_candidate_pairs()` also rejects explicit cross-listing contradictions
such as an `LGA1700` CPU paired with an `AM5` motherboard title, or DDR4 RAM
paired with a motherboard title that explicitly says DDR5. These pair checks
are negative evidence only: if one title omits a socket or memory generation,
the result remains `UNKNOWN` and the UI must not call it verified.

## Minimal example

```python
from Implementation.src.compatibility.validator import validate_build

result = validate_build(
    {
        "parts": {
            "CPU": {
                "model": "Ryzen 7 7800X3D",
                "socket": "AM5",
                "tdp_w": 120,
            },
            "GPU": {
                "interface": "PCIe x16",
                "length_mm": 300,
                "slots": 3,
                "board_power_w": 285,
                "recommended_psu_w": 750,
                "required_power_connectors": {"12VHPWR": 1},
            },
            "Motherboard": {
                "socket": "AM5",
                "supported_cpu_models": ["Ryzen 7 7800X3D"],
                "memory_types": ["DDR5"],
                "max_memory_gb": 128,
                "memory_slots": 4,
                "form_factor": "ATX",
                "pcie_x16_slots": 1,
                "storage_interfaces": ["M.2 NVMe", "SATA"],
                "required_power_connectors": {"EPS 8-pin": 1},
            },
            "RAM": {
                "memory_type": "DDR5",
                "capacity_gb": 32,
                "module_count": 2,
            },
            "SSD": {"interface": "M.2 NVMe", "capacity_gb": 1000},
            "PSU": {
                "wattage": 850,
                "form_factor": "ATX",
                "power_connectors": {"12VHPWR": 1, "EPS 8-pin": 2},
            },
            "Case": {
                "motherboard_form_factors": ["ATX", "Micro-ATX"],
                "psu_form_factors": ["ATX", "SFX"],
                "max_gpu_length_mm": 360,
                "max_gpu_slots": 4,
                "max_cooler_height_mm": 170,
            },
            "Cooler": {
                "supported_sockets": ["AM5"],
                "height_mm": 160,
                "cooling_capacity_w": 200,
            },
        }
    }
)
```

## Specification enrichment

`catalog/specification_enrichment.py` converts structured product-detail
label/value pairs into the fields consumed by the validator. The candidate-pool
collector first applies any reviewed local catalog match, then requests a
bounded number of direct-page or configured ScraperAPI searches for
still-incomplete offers. Missing fields may remain unverified.

Every parsed field retains evidence: the source type and URL, original
specification label/value, retrieval time, and parser version. Local reviewed
values take precedence over web values. Missing or ambiguous values remain
unknown. An explicit capacity or interface token in an exact offer title may be
used for RAM/SSD capacity discovery, but a title is never proof of socket,
physical clearance, CPU support, or power connectors. Product-family capacity
lists are rejected as ambiguous.

PCIe GPUs using fewer electrical lanes (for example, PCIe 4.0 x4) can pass the
physical x16-slot check. A newer link generation may produce a warning instead
of a false incompatibility. Cooler thermal-capacity ratings are advisory because
vendors do not publish a standardized value. When either the cooler rating or
CPU TDP is missing, the thermal comparison is UNKNOWN rather than a confirmed
pass. A favorable rating comparison does not establish sustained temperatures.

The API exposes `POST /api/compatibility/validate` for one structured build.
The NSGA-II pipeline in `optimizer/nsga2_optimizer.py` now generates complete
candidate combinations and submits every evaluated chromosome to this same
validator. Strict mode requires all modeled checks to be verified. Exploratory
mode can show builds with UNKNOWN checks, labeled for review, but excludes known
conflicts. Both modes also enforce budget, minimum capacity, and performance
data constraints. The count of passed checks is modeled-rule coverage, not a
probability that the build is compatible.
