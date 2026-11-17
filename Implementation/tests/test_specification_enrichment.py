import httpx

from Implementation.src.api.serp_api import SerpAPIClient
from Implementation.src.catalog.specification_enrichment import SpecificationEnricher


def details(*pairs):
    return {"product_results": {"specifications": [
        {"name": name, "value": value} for name, value in pairs
    ]}}


def test_structured_motherboard_and_case_specs_are_normalized_with_evidence():
    enricher = SpecificationEnricher()
    motherboard = enricher.enrich(
        "Motherboard",
        {},
        details(
            ("CPU Socket", "AM5"),
            ("Supported processors", "Ryzen 7 7800X3D, Ryzen 9 7950X"),
            ("Memory type", "DDR5"),
            ("Maximum memory", "128 GB"),
            ("DIMM slots", "4"),
            ("Form factor", "ATX"),
            ("PCIe x16 slots", "2"),
            ("PCI Express version", "5.0"),
            ("Storage connectors", "3 x M.2 NVMe, 4 x SATA"),
            ("Power connectors", "1 x ATX 24-pin, 2 x EPS 8-pin"),
        ),
        source_url="https://manufacturer.example/board",
    )
    assert motherboard["status"] == "SOURCE_CONFIRMED"
    assert motherboard["features"]["socket"] == "AM5"
    assert motherboard["features"]["memory_types"] == ["DDR5"]
    assert motherboard["features"]["storage_interfaces"] == ["M.2 NVMe", "SATA"]
    assert motherboard["evidence"]["socket"]["source_url"].startswith("https://")

    case = enricher.enrich(
        "Case",
        {},
        details(
            ("Motherboard support", "ATX, Micro-ATX, Mini-ITX"),
            ("PSU form factor", "ATX, SFX"),
            ("Maximum GPU length", "36 cm"),
            ("Expansion slots", "7"),
            ("Maximum CPU cooler height", "170 mm"),
        ),
    )
    assert case["status"] == "SOURCE_CONFIRMED"
    assert case["features"]["max_gpu_length_mm"] == 360
    assert "Micro-ATX" in case["features"]["motherboard_form_factors"]


def test_product_detail_lookup_is_cached_and_api_key_is_not_returned(tmp_path):
    calls = []

    def provider(request):
        calls.append(dict(request.url.params))
        return httpx.Response(
            200,
            json=details(("Wattage", "850 W"), ("Form factor", "ATX")),
        )

    client = SerpAPIClient(
        "private-key",
        tmp_path,
        httpx.MockTransport(provider),
        cache_seconds=60,
    )
    token = "x" * 40
    first = client.product_details(token)
    second = client.product_details(token)
    assert first["cached"] is False
    assert second["cached"] is True
    assert len(calls) == 1
    assert calls[0]["engine"] == "google_immersive_product"
    assert "private-key" not in str(first)


def test_capacity_parser_rejects_product_family_variant_lists():
    enricher = SpecificationEnricher()
    ambiguous = enricher.enrich(
        "SSD",
        {},
        details(("Capacity", "250 GB, 500 GB, 1 TB, 2 TB, 4 TB")),
    )
    assert "capacity_gb" not in ambiguous["features"]
    assert "capacity_gb" in ambiguous["missing_fields"]

    exact = enricher.enrich(
        "SSD",
        {},
        {"description": "Samsung 990 1TB PCIe Gen 4 NVMe SSD"},
    )
    assert exact["features"]["capacity_gb"] == 1000
    assert exact["features"]["interface"] == "M.2 NVMe"

    model_number = enricher.enrich(
        "SSD", {}, {"description": "Western Digital WD Black SN770"}
    )
    assert "capacity_gb" not in model_number["features"]
