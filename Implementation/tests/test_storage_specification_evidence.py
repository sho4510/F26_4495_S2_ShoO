import json

import pytest

from Implementation.src.catalog.specification_enrichment import SpecificationEnricher
from Implementation.src.catalog.specification_store import SpecificationStore, sanitize_specifications
from Implementation.src.catalog.storage_interface import storage_interfaces
from Implementation.src.candidates.candidate_pool import sanitize_candidate_snapshot
from Implementation.src.compatibility.validator import validate_build


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("M.2 SATA", ["M.2 SATA"]),
        ("M.2 NVMe", ["M.2 NVMe"]),
        ("3 x M.2 and 6 x SATA 6Gb/s", ["M.2", "SATA"]),
        ("3 x M.2 slots 6 x SATA ports", ["SATA", "M.2"]),
        ("M.2", ["M.2"]),
        ("NVMe", ["NVMe"]),
        ("U.2 NVMe", ["NVMe"]),
        ("M.2 NVMe / SATA", ["M.2 NVMe", "SATA"]),
        ("M.2 SATA / NVMe", ["M.2 SATA", "NVMe"]),
    ],
)
def test_source_text_never_creates_an_unstated_protocol(source, expected):
    assert storage_interfaces(source) == expected


def storage_check(ssd, motherboard):
    result = validate_build({"parts": {"SSD": ssd, "Motherboard": motherboard}})
    return next(c["status"] for c in result["checks"]["pcie"]["clauses"]
                if c["id"] == "pcie.storage_interface")


def test_enrichment_does_not_make_generic_connectors_nvme():
    enricher = SpecificationEnricher()
    board = enricher.enrich("Motherboard", {}, {"Storage interface": "3 x M.2 and 6 x SATA 6Gb/s"})
    drive = enricher.enrich("SSD", {}, {"Interface": "M.2 NVMe"})
    assert board["features"]["storage_interfaces"] == ["M.2", "SATA"]
    assert storage_check(drive["features"], board["features"]) == "UNKNOWN"


def test_enrichment_preserves_sata_protocol_and_rejects_incompatible_board():
    drive = SpecificationEnricher().enrich("SSD", {}, {"Interface": "M.2 SATA"})
    assert drive["features"]["interface"] == "M.2 SATA"
    assert storage_check(drive["features"], {"storage_interfaces": ["M.2 NVMe"]}) == "FAIL"


def test_enrichment_does_not_assume_nvme_is_m2():
    drive = SpecificationEnricher().enrich("SSD", {}, {"Interface": "U.2 NVMe"})
    assert drive["features"]["interface"] == "NVMe"
    assert storage_check(drive["features"], {"storage_interfaces": ["M.2 NVMe"]}) == "UNKNOWN"


def test_old_ssd_evidence_cannot_mislabel_m2_sata_as_nvme():
    features, _, issues = sanitize_specifications(
        "SSD", {"interface": "M.2 NVMe"},
        {"interface": {"source_value": "M.2 SATA"}}, {},
    )
    assert features["interface"] == "M.2 SATA"
    assert issues[0]["code"] == "STORAGE_INTERFACE_EVIDENCE_MISMATCH"
    assert storage_check(features, {"storage_interfaces": ["M.2 NVMe"]}) == "FAIL"


def test_do_not_reinterpret_specifications_without_recorded_source_value():
    features, _, issues = sanitize_specifications("SSD", {"interface": "M.2 NVMe"}, {}, {})
    assert features == {"interface": "M.2 NVMe"}
    assert issues == []


def test_cached_candidate_without_evidence_uses_corrected_stored_value():
    class Store:
        def lookup(self, component, identifiers):
            return {
                "features": {"storage_interfaces": ["M.2", "SATA"]},
                "evidence": {"storage_interfaces": {"source_value": "3 x M.2 and 6 x SATA"}},
                "sanitization_issues": [{"field": "storage_interfaces", "code": "STORAGE_INTERFACE_EVIDENCE_MISMATCH"}],
            }

    candidate = {"component": "Motherboard", "features": {"storage_interfaces": ["M.2 NVMe", "SATA"]}}
    corrected = sanitize_candidate_snapshot(candidate, Store())
    assert corrected["features"]["storage_interfaces"] == ["M.2", "SATA"]
    assert storage_check({"interface": "M.2 NVMe"}, corrected["features"]) == "UNKNOWN"
    assert candidate["features"]["storage_interfaces"] == ["M.2 NVMe", "SATA"]


def test_independently_supported_new_candidate_is_not_overwritten():
    class Store:
        def lookup(self, component, identifiers):
            return {"features": {"storage_interfaces": ["M.2"]},
                    "sanitization_issues": [{"field": "storage_interfaces", "code": "STORAGE_INTERFACE_EVIDENCE_MISMATCH"}]}

    candidate = {"component": "Motherboard", "features": {"storage_interfaces": ["M.2 NVMe"]},
                 "compatibility_evidence": {"storage_interfaces": {"source_value": "M.2 NVMe"}}}
    corrected = sanitize_candidate_snapshot(candidate, Store())
    assert corrected["features"]["storage_interfaces"] == ["M.2 NVMe"]


def test_existing_storage_claim_is_sanitized_on_read_without_changing_database(tmp_path):
    store = SpecificationStore(tmp_path / "specs.sqlite3")
    ids = {"brand": "Example", "mpn": "Board-1"}
    store.upsert("Motherboard", ids, {}, source_type="manual")
    old_features = {"storage_interfaces": ["M.2 NVMe", "SATA"]}
    evidence = {"storage_interfaces": {"source_value": "3 x M.2 and 6 x SATA 6Gb/s"}}
    with store._connect() as conn:
        conn.execute("UPDATE component_specifications SET features_json = ?, evidence_json = ?",
                     (json.dumps(old_features), json.dumps(evidence)))

    result = store.lookup("Motherboard", ids)
    assert result["features"]["storage_interfaces"] == ["M.2", "SATA"]
    assert result["sanitization_issues"][0]["code"] == "STORAGE_INTERFACE_EVIDENCE_MISMATCH"
    assert storage_check({"interface": "M.2 NVMe"}, result["features"]) == "UNKNOWN"
    with store._connect() as conn:
        raw = conn.execute("SELECT features_json FROM component_specifications").fetchone()
    assert json.loads(raw["features_json"]) == old_features
