from Implementation.src.candidates.candidate_pool import (
    CandidatePoolBuilder,
    CandidatePoolStore,
)
from Implementation.src.catalog.specification_store import SpecificationStore


class FakeSpecificationSearch:
    configured = True

    def __init__(self):
        self.detail_calls = 0

    def search(self, *args, **kwargs):
        return {
            "cached": False,
            "results": [
                {
                    "title": "Example 850 W Power Supply",
                    "brand": "Example",
                    "mpn": "PSU-850-ATX",
                    "page_token": "x" * 40,
                    "product_id": "product-1",
                    "merchant": "Example store",
                    "url": "https://example.com/psu-850",
                    "price": 120,
                    "currency": "CAD",
                    "condition": "New",
                }
            ],
        }

    def product_details(self, *args, **kwargs):
        self.detail_calls += 1
        return {
            "cached": False,
            "details": {
                "product_results": {
                    "specifications": [
                        {"name": "Brand", "value": "Example"},
                        {"name": "MPN", "value": "PSU-850-ATX"},
                        {"name": "Wattage", "value": "850 W"},
                        {"name": "PSU form factor", "value": "ATX"},
                        {
                            "name": "Connectors",
                            "value": "1 x 12VHPWR, 2 x PCIe 8-pin, 2 x EPS 8-pin",
                        },
                    ]
                }
            },
        }


class IncompleteSpecificationSearch(FakeSpecificationSearch):
    def product_details(self, *args, **kwargs):
        self.detail_calls += 1
        return {
            "cached": False,
            "details": {
                "product_results": {
                    "specifications": [
                        {"name": "Brand", "value": "Example"},
                        {"name": "MPN", "value": "PSU-850-ATX"},
                        {"name": "Wattage", "value": "850 W"},
                    ]
                }
            },
        }


class FakeIcecat:
    configured = True

    def __init__(self):
        self.calls = 0

    @staticmethod
    def can_lookup(identifiers):
        return bool(identifiers.get("brand") and identifiers.get("mpn"))

    def lookup(self, identifiers):
        self.calls += 1
        return {
            "configured": True,
            "found": True,
            "cached": False,
            "source_url": "https://live.icecat.biz/api?lang=EN&icecat_id=123",
            "identifiers": identifiers,
            "details": {
                "product_results": {
                    "specifications": [
                        {"name": "Power output", "value": "850 W"},
                        {"name": "PSU form factor", "value": "ATX"},
                        {
                            "name": "Connectors",
                            "value": "2 x PCIe 8-pin, 2 x EPS 8-pin",
                        },
                    ]
                }
            },
        }

def plan():
    return {
        "request": {
            "budget": 2000.0,
            "country": "ca",
            "location": None,
            "currency": "CAD",
            "profile": "balanced_compute",
            "condition": "new",
            "minimums": {"ram_gb": 16.0, "vram_gb": 0.0, "storage_gb": 500.0},
        },
        "searches": [
            {
                "component": "PSU",
                "band": 1,
                "query": "ATX new",
                "min_price": 1,
                "max_price": 300,
                "limit": 20,
            }
        ],
        "estimated_max_serpapi_calls": 4,
    }


def test_product_details_are_saved_and_reused_without_a_second_detail_call(tmp_path):
    pool_store = CandidatePoolStore(tmp_path / "pools")
    specification_store = SpecificationStore(tmp_path / "component_specs.sqlite3")
    search = FakeSpecificationSearch()

    first = pool_store.create(plan())
    CandidatePoolBuilder(
        search,
        None,
        None,
        pool_store,
        specification_store=specification_store,
    ).build(first["pool_id"], plan())
    first_pool = pool_store.read_pool(first["pool_id"])
    assert search.detail_calls == 1
    assert first_pool["candidates"][0]["features"]["wattage"] == 850
    assert first_pool["candidates"][0]["local_specification_id"]
    assert specification_store.stats()["records"] == 1

    second = pool_store.create(plan())
    CandidatePoolBuilder(
        search,
        None,
        None,
        pool_store,
        specification_store=specification_store,
    ).build(second["pool_id"], plan())
    assert search.detail_calls == 1
    assert pool_store.read_status(second["pool_id"])["api_calls"][
        "local_specification_hits"
    ] == 1


def test_open_icecat_completes_and_persists_missing_exact_product_specs(tmp_path):
    pool_store = CandidatePoolStore(tmp_path / "pools")
    specification_store = SpecificationStore(tmp_path / "component_specs.sqlite3")
    search, icecat = IncompleteSpecificationSearch(), FakeIcecat()
    created = pool_store.create(plan())

    CandidatePoolBuilder(
        search,
        None,
        None,
        pool_store,
        specification_store=specification_store,
        icecat=icecat,
    ).build(created["pool_id"], plan())

    candidate = pool_store.read_pool(created["pool_id"])["candidates"][0]
    status = pool_store.read_status(created["pool_id"])
    assert icecat.calls == 1
    assert candidate["features"]["form_factor"] == "ATX"
    assert candidate["features"]["power_connectors"] == {
        "EPS 8-pin": 2,
        "PCIe 8-pin": 2,
    }
    assert candidate["missing_compatibility_fields"] == []
    assert candidate["compatibility_evidence"]["form_factor"]["source_type"] == "open_icecat"
    assert status["api_calls"]["open_icecat_matches"] == 1
    saved = specification_store.lookup(
        "PSU", {"brand": "Example", "mpn": "PSU-850-ATX"}
    )
    assert saved["source_type"] == "open_icecat"
