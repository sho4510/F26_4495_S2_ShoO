from Implementation.src.candidates.candidate_pool import (
    CandidatePoolBuilder,
    CandidatePoolStore,
    create_search_plan,
)
from Implementation.src.catalog.specification_store import SpecificationIdentityConflict


class StoreWithConflict:
    def lookup(self, component, identifiers):
        return None

    def upsert(self, component, identifiers, features, evidence=None, **kwargs):
        if identifiers.get("mpn") == "BAD-850":
            raise SpecificationIdentityConflict("Conflicting explicit product identifiers")
        return {"spec_id": "good-spec"}


class SearchWithTwoProducts:
    provider_mode = "custom"

    def search(self, *args, **kwargs):
        return {"cached": True, "results": [
            {"title": "Example PSU BAD-850", "brand": "Example", "mpn": "BAD-850",
             "page_token": "BAD-850", "product_id": "bad", "merchant": "Example",
             "url": "https://example.com/bad", "price": 100, "currency": "CAD", "condition": "new"},
            {"title": "Example PSU GOOD-850", "brand": "Example", "mpn": "GOOD-850",
             "page_token": "GOOD-850", "product_id": "good", "merchant": "Example",
             "url": "https://example.com/good", "price": 110, "currency": "CAD", "condition": "new"},
        ]}

    def product_details(self, token, country):
        return {"cached": True, "details": {"product_results": {"specifications": [
            {"name": "Brand", "value": "Example"}, {"name": "MPN", "value": token},
            {"name": "Wattage", "value": "850 W"},
        ]}}}


def test_catalog_conflict_excludes_only_the_affected_candidate(tmp_path):
    plan = create_search_plan({"budget": 2000}, components=["PSU"])
    plan["searches"] = plan["searches"][:1]
    plan["fallback_search_calls"] = 0
    plan["skip_dependency_search"] = True
    pool_store = CandidatePoolStore(tmp_path / "pools")
    created = pool_store.create(plan)
    CandidatePoolBuilder(SearchWithTwoProducts(), None, None, pool_store,
                         specification_store=StoreWithConflict()).build(created["pool_id"], plan)
    status = pool_store.read_status(created["pool_id"])
    pool = pool_store.read_pool(created["pool_id"])
    assert status["status"] == "PARTIAL"
    assert any(item["code"] == "SPECIFICATION_IDENTITY_CONFLICT" for item in status["errors"])
    assert [candidate["identifiers"]["mpn"] for candidate in pool["candidates"]] == ["GOOD-850"]
    assert pool["candidates"][0]["features"]["wattage"] == 850


def test_conflicting_discovered_product_is_not_attached(tmp_path):
    builder = CandidatePoolBuilder(None, None, None, CandidatePoolStore(tmp_path),
                                   specification_store=StoreWithConflict())
    detail = {"source_url": "https://example.com/bad", "title": "Example PSU BAD-850",
              "details": {"product_results": {"specifications": [
                  {"name": "Brand", "value": "Example"}, {"name": "MPN", "value": "BAD-850"},
                  {"name": "Wattage", "value": "850 W"},
              ]}}}
    request = {"currency": "CAD", "condition": "new", "minimums": {}}
    result = builder._discovered_candidate({"component": "PSU", "identifiers": {}}, {}, detail, request)
    assert result is None
