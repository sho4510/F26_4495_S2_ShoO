# Compatibility validator

`validator.py` applies deterministic rules to one structured PC build. It is
not a machine-learning model and does not infer specifications from product
names.

The validator returns:

- `COMPATIBLE`: every required check passed;
- `INCOMPATIBLE`: at least one explicit rule failed; or
- `UNVERIFIED`: no explicit mismatch was found, but required data is missing.

Only `COMPATIBLE` builds return `ready_for_ea: true`. The `compatibility`
mapping uses the same `socket`, `memory`, `pcie`, `case_fit`, `psu`, and
`cooling` keys expected by `scorer/component_scoring.py`.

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

The next pipeline stage must populate these fields from a reviewed component
catalog before calling the validator. SerpAPI titles and prices alone are not
enough to mark a build compatible.
