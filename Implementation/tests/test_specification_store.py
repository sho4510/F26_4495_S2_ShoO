import json

from Implementation.src.catalog.specification_enrichment import extract_identifiers
from Implementation.src.catalog.specification_store import SpecificationStore


def test_exact_identifier_lookup_persists_and_never_uses_a_title(tmp_path):
    path = tmp_path / "component_specs.sqlite3"
    store = SpecificationStore(path)
    saved = store.upsert(
        "GPU",
        {"brand": "Example", "mpn": "GPU-ABC-12G", "gtin": "123456789012"},
        {"length_mm": 300, "slots": 3},
        source_type="manufacturer",
        source_url="https://manufacturer.example/gpu-abc",
        status="PARTIAL_SPECIFICATIONS",
    )
    assert saved["features"]["length_mm"] == 300
    reopened = SpecificationStore(path)
    assert reopened.lookup("GPU", {"gtin": "123456789012"})["spec_id"] == saved["spec_id"]
    assert reopened.lookup("GPU", {"brand": "Example", "mpn": "GPU-ABC-12G"})["features"]["slots"] == 3
    # A product title is deliberately not an accepted identity.
    assert reopened.lookup("GPU", {"title": "Example GPU-ABC-12G"}) is None

    provider = store.upsert(
        "Cooler",
        {"provider_product_id": "google-product-123"},
        {"height_mm": 155},
        source_type="serpapi_immersive_product",
    )
    assert store.lookup(
        "Cooler", {"provider_product_id": "google-product-123"}
    )["spec_id"] == provider["spec_id"]


def test_higher_priority_sources_replace_fields_but_lower_priority_sources_do_not(tmp_path):
    store = SpecificationStore(tmp_path / "specs.sqlite3")
    identity = {"brand": "Example", "mpn": "PSU-850"}
    store.upsert(
        "PSU",
        identity,
        {"wattage": 800, "form_factor": "ATX"},
        source_type="serpapi_immersive_product",
    )
    store.upsert(
        "PSU",
        identity,
        {"wattage": 850},
        source_type="manufacturer",
    )
    result = store.upsert(
        "PSU",
        identity,
        {"wattage": 750},
        source_type="retailer",
    )
    assert result["features"] == {"form_factor": "ATX", "wattage": 850}
    assert result["evidence"]["wattage"]["source_type"] == "manufacturer"
    assert store.stats() == {
        "database": "specs.sqlite3",
        "records": 1,
        "by_component": {"PSU": 1},
    }


def test_explicit_identifiers_are_extracted_from_listing_and_structured_details():
    identifiers = extract_identifiers(
        {
            "brand": "MSI",
            "mpn": "MAG-B650-TOMAHAWK",
            "product_id": "product-1",
        },
        {
            "product_results": {
                "specifications": [
                    {"name": "GTIN", "value": "1234567890123"},
                    {"name": "Model Number", "value": "MAG B650 TOMAHAWK WIFI"},
                ]
            }
        },
    )
    assert identifiers == {
        "brand": "MSI",
        "mpn": "MAG-B650-TOMAHAWK",
        "model": "MAG B650 TOMAHAWK WIFI",
        "gtin": "1234567890123",
        "provider_product_id": "product-1",
    }


def test_manual_import_shape_is_json_serializable(tmp_path):
    store = SpecificationStore(tmp_path / "specs.sqlite3")
    record = store.upsert(
        "Case",
        {"brand": "Example", "model": "Tower One"},
        {"max_gpu_length_mm": 360},
        source_type="manual_verified",
        status="SOURCE_CONFIRMED",
    )
    assert json.loads(json.dumps(record))["status"] == "SOURCE_CONFIRMED"
