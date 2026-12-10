import pytest

from Implementation.src.compatibility.validator import validate_build


@pytest.mark.parametrize(
    ("ssd_interface", "board_interfaces", "expected"),
    [
        ("M.2 NVMe", ["M.2 SATA"], "FAIL"),
        ("M.2 SATA", ["M.2 NVMe"], "FAIL"),
        ("M.2 NVMe", ["M.2 NVMe"], "PASS"),
        ("M.2 SATA", ["M.2 SATA"], "PASS"),
        ("M.2 NVMe", ["M.2"], "UNKNOWN"),
        ("M.2", ["M.2 NVMe"], "UNKNOWN"),
        ("M.2 NVMe", ["SATA", "M.2"], "UNKNOWN"),
        ("M.2 NVMe", ["SATA"], "FAIL"),
        ("M.2 NVMe", ["M.2 NVMe", "SATA"], "PASS"),
        ("M.2 SATA", ["M.2 NVMe / SATA"], "UNKNOWN"),
        ("M.2 SATA", ["M.2 NVMe, SATA"], "UNKNOWN"),
        ("M.2 NVMe", ["M.2 NVMe / SATA"], "PASS"),
        ("M.2 SATA", ["M.2 SATA / NVMe"], "PASS"),
        ("M.2 NVMe", ["M.2 SATA / NVMe"], "UNKNOWN"),
        ("M.2 SATA", ["M.2 NVMe", "SATA"], "UNKNOWN"),
        ("U.2 NVMe", ["M.2 NVMe"], "UNKNOWN"),
        ("NVMe", ["M.2 NVMe"], "UNKNOWN"),
        ("M.2 NVMe", ["NVMe"], "UNKNOWN"),
        ("PCIe SSD", ["M.2 NVMe"], "UNKNOWN"),
        ("M.2 NVMe", ["PCIe 4.0"], "UNKNOWN"),
        ("PCIe SSD", ["PCIe 4.0"], "UNKNOWN"),
    ],
)
def test_storage_requires_matching_protocol(ssd_interface, board_interfaces, expected):
    result = validate_build({"parts": {
        "SSD": {"interface": ssd_interface},
        "Motherboard": {"storage_interfaces": board_interfaces},
    }})
    clause = next(c for c in result["checks"]["pcie"]["clauses"]
                  if c["id"] == "pcie.storage_interface")
    assert clause["status"] == expected
