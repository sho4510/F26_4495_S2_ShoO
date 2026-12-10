"""BIOS confirmation is evidence only for its specifically named CPU."""

import pytest

from Implementation.src.compatibility.validator import validate_build


BIOS_WARNING = "Installed motherboard BIOS support for the selected CPU is not verified."


@pytest.mark.parametrize(
    ("selected", "verified", "confirmed", "warning", "failure"),
    [
        ("Ryzen 7 7800X3D", "Ryzen 7 7800X3D", True, False, False),
        ("Ryzen 7 7800X3D", "Ryzen 7 7700", True, True, False),
        ("Ryzen 7 7800X3D", None, True, True, False),
        (None, "Ryzen 7 7800X3D", True, True, False),
        ("Ryzen 7 7800X3D", "Ryzen 7 7800X3D", False, False, True),
        ("Ryzen 7 7800X3D", "Ryzen 7 7700", False, True, False),
        ("Ryzen 7 7800X3D", "Ryzen 7 7800X3D", None, True, False),
    ],
)
def test_bios_result_applies_only_to_selected_cpu(
    selected, verified, confirmed, warning, failure
):
    result = validate_build(
        {
            "parts": {
                "CPU": {"model": selected},
                "Motherboard": {
                    "bios_verified_cpu_model": verified,
                    "bios_cpu_support_confirmed": confirmed,
                },
            }
        }
    )
    assert (BIOS_WARNING in result["warnings"]) is warning
    assert ("socket.bios" in result["failures"]) is failure
