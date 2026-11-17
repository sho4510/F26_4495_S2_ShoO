import httpx

from Implementation.src.catalog.icecat_client import IcecatClient


def icecat_payload(brand="Example", mpn="PSU-850"):
    return {
        "msg": "OK",
        "data": {
            "GeneralInfo": {
                "IcecatId": 123,
                "Brand": brand,
                "BrandPartCode": mpn,
                "GTIN": ["1234567890123"],
            },
            "FeaturesGroups": [
                {
                    "Features": [
                        {
                            "PresentationValue": "850 W",
                            "Feature": {"Name": {"Value": "Power output"}},
                        },
                        {
                            "PresentationValue": "ATX",
                            "Feature": {"Name": {"Value": "Form factor"}},
                        },
                    ]
                }
            ],
        },
    }


def test_exact_brand_mpn_lookup_is_cached_without_exposing_credentials(tmp_path):
    calls = []

    def provider(request):
        calls.append(request)
        return httpx.Response(200, json=icecat_payload())

    client = IcecatClient(
        username="private-user",
        cache_dir=tmp_path,
        transport=httpx.MockTransport(provider),
    )
    identifiers = {"brand": "Example", "mpn": "PSU-850"}
    first = client.lookup(identifiers)
    second = client.lookup(identifiers)

    assert first["found"] is True
    assert first["cached"] is False
    assert second["cached"] is True
    assert len(calls) == 1
    assert first["details"]["product_results"]["specifications"] == [
        {"name": "Power output", "value": "850 W"},
        {"name": "Form factor", "value": "ATX"},
    ]
    assert "private-user" not in str(first)


def test_identifier_mismatch_is_rejected_and_provider_id_alone_is_not_queried(
    tmp_path,
):
    calls = 0

    def provider(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=icecat_payload(mpn="DIFFERENT"))

    client = IcecatClient(
        username="user",
        cache_dir=tmp_path,
        transport=httpx.MockTransport(provider),
    )
    assert client.lookup({"provider_product_id": "google-1"})["found"] is False
    assert calls == 0
    assert client.lookup({"brand": "Example", "mpn": "PSU-850"})["found"] is False
    assert calls == 1
