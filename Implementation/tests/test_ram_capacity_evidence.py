import json

import pytest

from Implementation.src.catalog.specification_store import SpecificationStore, sanitize_specifications
from Implementation.src.candidates.candidate_pool import sanitize_candidate_snapshot


SOURCE = ("https://www.corsair.com/us/en/p/memory/cmw16gx4m2c3200c16/"
          "vengeancea-rgb-pro-16gb-2-x-8gb-ddr4-dram-3200mhz-c16-memory-kit-a-black-cmw16gx4m2c3200c16")


def test_specific_conflicting_capacity_is_unknown_without_inventing_product_identity():
    features, evidence, issues = sanitize_specifications(
        "RAM", {"capacity_gb": 32},
        {"capacity_gb": {"source_value": "32 GB", "source_url": SOURCE}}, {"brand": "CORSAIR"},
    )
    assert "capacity_gb" not in features
    assert "capacity_gb" not in evidence
    assert issues[0]["code"] == "RAM_CAPACITY_SOURCE_CONFLICT"


@pytest.mark.parametrize("source,capacity", [
    (SOURCE.replace("cmw16gx4m2c3200c16", "cmw32gx4m2c3200c16"), 32),
    (SOURCE.replace("www.corsair.com", "other.example"), 32),
    (SOURCE, 16),
    ("https://[invalid", 32),
])
def test_unrelated_source_or_capacity_is_unchanged(source, capacity):
    features, _, issues = sanitize_specifications(
        "RAM", {"capacity_gb": capacity}, {"capacity_gb": {"source_url": source}}, {},
    )
    assert features["capacity_gb"] == capacity
    assert not issues


def test_cached_candidate_is_sanitized():
    candidate = {"component": "RAM", "features": {"capacity_gb": 32},
                 "compatibility_evidence": {"capacity_gb": {"source_value": "32 GB", "source_url": SOURCE}}}
    assert "capacity_gb" not in sanitize_candidate_snapshot(candidate)["features"]
    assert candidate["features"]["capacity_gb"] == 32


def test_database_lookup_does_not_rewrite_conflicting_observation(tmp_path):
    store = SpecificationStore(tmp_path / "specs.sqlite3")
    ids = {"brand": "Corsair", "model": "record-1"}
    store.upsert("RAM", ids, {}, source_type="manual")
    original = {"capacity_gb": 32}
    evidence = {"capacity_gb": {"source_value": "32 GB", "source_url": SOURCE}}
    with store._connect() as conn:
        conn.execute("UPDATE component_specifications SET features_json = ?, evidence_json = ?",
                     (json.dumps(original), json.dumps(evidence)))
    record = store.lookup("RAM", ids)
    assert "capacity_gb" not in record["features"]
    assert record["sanitization_issues"][0]["code"] == "RAM_CAPACITY_SOURCE_CONFLICT"
    with store._connect() as conn:
        raw = conn.execute("SELECT features_json, evidence_json FROM component_specifications").fetchone()
    assert json.loads(raw["features_json"]) == original
    assert json.loads(raw["evidence_json"]) == evidence
