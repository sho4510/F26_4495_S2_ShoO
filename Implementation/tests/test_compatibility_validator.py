import copy

import pytest

from Implementation.src.compatibility.validator import validate_build


@pytest.fixture
def compatible_build():
    return {
        "parts": {
            "CPU": {"model": "Ryzen 7 7800X3D", "socket": "AM5", "tdp_w": 120},
            "GPU": {
                "interface": "PCIe x16",
                "pcie_generation": 5,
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
                "pcie_generation": 4,
                "storage_interfaces": ["M.2 NVMe", "SATA"],
                "required_power_connectors": {"EPS 8-pin": 1},
            },
            "RAM": {"memory_type": "DDR5", "capacity_gb": 32, "module_count": 2},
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


def test_complete_compatible_build_passes_every_gate(compatible_build):
    result = validate_build(compatible_build)
    assert result["status"] == "COMPATIBLE"
    assert result["ready_for_ea"] is True
    assert result["failures"] == []
    assert result["missing_fields"] == []
    assert result["compatibility"] == {
        "socket": True,
        "memory": True,
        "pcie": True,
        "case_fit": True,
        "psu": True,
        "cooling": True,
    }
    assert "lower link speed" in result["warnings"][0]


def test_explicit_mismatches_make_build_incompatible(compatible_build):
    build = copy.deepcopy(compatible_build)
    parts = build["parts"]
    parts["Motherboard"].update(
        {
            "socket": "LGA1700",
            "memory_types": ["DDR4"],
            "form_factor": "E-ATX",
            "pcie_x16_slots": 0,
            "storage_interfaces": ["SATA"],
        }
    )
    parts["PSU"] = {"wattage": 500, "power_connectors": {"EPS 8-pin": 1}}
    parts["Case"].update(
        {"motherboard_form_factors": ["Mini-ITX"], "max_gpu_length_mm": 250}
    )
    parts["Cooler"] = {
        "supported_sockets": ["LGA1700"],
        "height_mm": 180,
        "cooling_capacity_w": 65,
    }

    result = validate_build(build)
    assert result["status"] == "INCOMPATIBLE"
    assert result["ready_for_ea"] is False
    assert all(value is False for value in result["compatibility"].values())
    assert "socket.cpu_motherboard" in result["failures"]
    assert "psu.wattage" in result["failures"]
    assert "psu.connectors" in result["failures"]


def test_missing_specs_are_unverified_not_implicitly_compatible():
    result = validate_build(
        {"parts": {name: {} for name in ("CPU", "GPU", "Motherboard")}}
    )
    assert result["status"] == "UNVERIFIED"
    assert result["ready_for_ea"] is False
    assert set(result["compatibility"].values()) == {None}
    assert "CPU.socket" in result["missing_fields"]
    assert "PSU.wattage" in result["missing_fields"]
    assert result["policy"]["unknown_is_compatible"] is False


def test_narrower_pcie_gpu_connector_fits_x16_slot(compatible_build):
    build = copy.deepcopy(compatible_build)
    build["parts"]["GPU"]["interface"] = "PCIe 4.0 x4"

    result = validate_build(build)

    assert result["status"] == "COMPATIBLE"
    assert result["checks"]["pcie"]["status"] == "PASS"


def test_missing_nonstandard_cooler_capacity_is_advisory(compatible_build):
    build = copy.deepcopy(compatible_build)
    del build["parts"]["Cooler"]["cooling_capacity_w"]

    result = validate_build(build)

    assert result["status"] == "COMPATIBLE"
    assert "Cooler.cooling_capacity_w" not in result["missing_fields"]
    assert any("thermal capacity" in warning.lower() for warning in result["warnings"])


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"psu_headroom": 0.9}, ValueError),
        ({"other_components_power_w": -1}, ValueError),
    ],
)
def test_invalid_policy_values_are_rejected(compatible_build, kwargs, exception):
    with pytest.raises(exception):
        validate_build(compatible_build, **kwargs)


def test_build_must_be_a_mapping():
    with pytest.raises(TypeError):
        validate_build([])
