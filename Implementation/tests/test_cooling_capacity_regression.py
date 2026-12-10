import pytest

from Implementation.src.compatibility.validator import validate_build


@pytest.mark.parametrize(
    ("cpu", "cooler", "missing"),
    [
        ({"tdp_w": 120}, {}, {"Cooler.cooling_capacity_w"}),
        ({}, {"cooling_capacity_w": 200}, {"CPU.tdp_w"}),
        ({}, {}, {"Cooler.cooling_capacity_w", "CPU.tdp_w"}),
    ],
)
def test_missing_thermal_information_is_unknown(cpu, cooler, missing):
    result = validate_build({"parts": {"CPU": cpu, "Cooler": cooler}})
    capacity = next(row for row in result["checks"]["cooling"]["clauses"] if row["id"] == "cooling.capacity")
    assert capacity["status"] == "UNKNOWN"
    assert set(capacity["missing_fields"]) == missing
    assert missing <= set(result["missing_fields"])


def test_complete_thermal_rating_is_compared_but_still_advisory():
    result = validate_build({"parts": {"CPU": {"tdp_w": 120}, "Cooler": {"cooling_capacity_w": 200}}})
    capacity = next(row for row in result["checks"]["cooling"]["clauses"] if row["id"] == "cooling.capacity")
    assert capacity["status"] == "PASS"
    assert any("not standardized" in warning for warning in result["warnings"])
