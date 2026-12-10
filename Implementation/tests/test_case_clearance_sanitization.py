import json

import pytest

from Implementation.src.catalog.specification_store import SpecificationStore, sanitize_specifications
from Implementation.src.candidates.candidate_pool import sanitize_candidate_snapshot
from Implementation.src.compatibility.validator import validate_build


@pytest.mark.parametrize("field", ["max_gpu_length_mm", "max_cooler_height_mm", "max_psu_length_mm"])
@pytest.mark.parametrize("value", [8128, 4064, float("inf"), float("nan")])
def test_implausible_clearances_are_not_compatibility_evidence(field, value):
    cleaned, evidence, issues = sanitize_specifications(
        "Case", {field: value}, {field: {"source_value": "320 mm / 12.6 in"}}, {},
    )
    assert field not in cleaned
    assert field not in evidence
    assert issues[0]["code"] == "CASE_CLEARANCE_IMPLAUSIBLE"


@pytest.mark.parametrize("field", ["max_gpu_length_mm", "max_cooler_height_mm", "max_psu_length_mm"])
def test_normal_clearance_is_preserved(field):
    cleaned, evidence, issues = sanitize_specifications(
        "Case", {field: 320}, {field: {"source_value": "320 mm"}}, {},
    )
    assert cleaned[field] == 320
    assert evidence[field]["source_value"] == "320 mm"
    assert issues == []


def test_cached_bad_values_do_not_pass_gpu_or_cooler_fit():
    candidate = sanitize_candidate_snapshot({"component": "Case", "features": {
        "max_gpu_length_mm": 8128, "max_cooler_height_mm": 4064,
    }})
    result = validate_build({"parts": {
        "GPU": {"length_mm": 330}, "Cooler": {"height_mm": 160},
        "Case": candidate["features"],
    }})
    gpu = next(c for c in result["checks"]["case_fit"]["clauses"] if c["id"] == "case_fit.gpu_length")
    cooler = next(c for c in result["checks"]["cooling"]["clauses"] if c["id"] == "cooling.height")
    assert gpu["status"] == "UNKNOWN"
    assert cooler["status"] == "UNKNOWN"


def test_legacy_database_row_is_not_rewritten_during_lookup(tmp_path):
    store = SpecificationStore(tmp_path / "specs.sqlite3")
    ids = {"brand": "Example", "mpn": "Case-1"}
    store.upsert("Case", ids, {}, source_type="manual")
    original = {"max_gpu_length_mm": 8128, "max_cooler_height_mm": 4064}
    with store._connect() as conn:
        conn.execute("UPDATE component_specifications SET features_json = ?", (json.dumps(original),))
    record = store.lookup("Case", ids)
    assert record["features"] == {}
    assert len(record["sanitization_issues"]) == 2
    with store._connect() as conn:
        raw = conn.execute("SELECT features_json FROM component_specifications").fetchone()
    assert json.loads(raw["features_json"]) == original
