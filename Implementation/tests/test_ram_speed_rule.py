"""Regression cases for rated RAM speed versus a board's stated maximum."""

from Implementation.src.compatibility.validator import validate_build


def _speed_clause(ram_speed, motherboard_max, policy="exploratory"):
    result = validate_build(
        {"RAM": {"speed_mt_s": ram_speed},
         "Motherboard": {"max_memory_speed_mt_s": motherboard_max}},
        compatibility_policy=policy,
    )
    clause = next(row for row in result["checks"]["memory"]["clauses"]
                  if row["id"] == "memory.speed")
    return result, clause


def test_faster_rated_ram_is_unverified_not_incompatible():
    for policy in ("strict", "exploratory"):
        result, clause = _speed_clause(3600, 3200, policy)
        assert clause["status"] == "UNKNOWN"
        assert "memory.speed" not in result["failures"]
        assert "RAM.verified_operating_speed_and_profile" in clause["missing_fields"]
        assert any("below its rated speed" in warning for warning in result["warnings"])


def test_rated_speed_within_limit_is_not_rejected():
    result, clause = _speed_clause(3200, 3600)
    assert clause["status"] == "PASS"
    assert "memory.speed" not in result["failures"]


def test_missing_maximum_remains_unknown():
    result, clause = _speed_clause(3600, None)
    assert clause["status"] == "UNKNOWN"
    assert "Motherboard.max_memory_speed_mt_s" in clause["missing_fields"]
    assert "memory.speed" not in result["failures"]
