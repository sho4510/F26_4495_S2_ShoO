"""Integration tests against an explicitly provided disposable PostgreSQL DB."""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from Implementation.src.catalog.postgres_specification_store import (
    PostgresSpecificationStore,
    SpecificationIdentityConflict,
)


@pytest.fixture
def catalog():
    url = os.getenv("SPECIFICATION_POSTGRES_TEST_URL")
    if not url:
        pytest.skip("Set SPECIFICATION_POSTGRES_TEST_URL to a disposable test database")
    return PostgresSpecificationStore(url)


def unique():
    return uuid.uuid4().hex


def test_reopen_retains_evidence_and_prioritizes_manufacturer(catalog):
    suffix = unique()
    ids = {"brand": "test-" + suffix, "mpn": "sku-" + suffix}
    first = catalog.upsert("GPU", ids, {"length_mm": 200}, source_type="manufacturer", source_url="https://example.com/product")
    catalog.upsert("GPU", ids, {"length_mm": 300, "vram_gb": 16}, source_type="retailer", source_url="https://example.org/product")
    reopened = PostgresSpecificationStore(catalog._database_url)
    saved = reopened.lookup("GPU", ids)
    assert saved["spec_id"] == first["spec_id"]
    assert saved["features"]["length_mm"] == 200
    assert saved["features"]["vram_gb"] == 16
    assert saved["evidence"]["length_mm"]["source_type"] == "manufacturer"
    assert saved["evidence"]["length_mm"]["source_url"] == "https://example.com/product"
    assert "postgres" in reopened.stats()["database"]
    assert catalog._database_url not in str(reopened.stats())


def test_conflicting_identifiers_are_never_merged(catalog):
    suffix = unique()
    first = {"brand": "test-" + suffix, "mpn": "sku-" + suffix, "provider_product_id": "offer-" + suffix}
    catalog.upsert("GPU", first, {"length_mm": 200}, source_type="manufacturer")
    with pytest.raises(SpecificationIdentityConflict):
        catalog.upsert("GPU", {**first, "mpn": "different-" + suffix}, {"length_mm": 300}, source_type="retailer")
    assert catalog.lookup("GPU", first)["features"]["length_mm"] == 200
    assert catalog.lookup("GPU", {**first, "mpn": "different-" + suffix}) is None


def test_concurrent_writes_do_not_lose_distinct_fields(catalog):
    suffix = unique()
    ids = {"brand": "test-" + suffix, "mpn": "sku-" + suffix}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(catalog.upsert, "CPU", ids, {f"field_{i}": i + 1}, source_type="retailer") for i in range(4)]
        for future in futures:
            future.result()
    assert all(catalog.lookup("CPU", ids)["features"][f"field_{i}"] == i + 1 for i in range(4))


def test_search_does_not_match_every_gtin_when_query_has_no_digits(catalog):
    token = "testbrand" + unique()
    catalog.upsert("CPU", {"brand": token, "mpn": "sku" + unique()}, {"socket": "AM5"}, source_type="manufacturer")
    matches = catalog.search("CPU", token)
    assert len(matches) == 1
    assert matches[0]["identifiers"]["brand"] == token


def test_ambiguous_model_lookup_does_not_choose_random_variant(catalog):
    token = unique()
    for variant in ("a", "b"):
        catalog.upsert("RAM", {"brand": "brand" + token, "model": "model" + token, "mpn": variant + token}, {"capacity_gb": 16}, source_type="retailer")
    assert catalog.lookup("RAM", {"brand": "brand" + token, "model": "model" + token}) is None
