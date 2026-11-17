import copy
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from Implementation.src.api.prediction_model_api import create_app
from Implementation.src.api.serp_api import SearchError, SerpAPIClient, safe_url
from Implementation.src.catalog.feature_catalog import FeatureCatalog
from Implementation.src.runtime.model_inference import (
    DEFAULT_PREPARED,
    ComponentPredictor,
)


@pytest.fixture(scope="module")
def predictor():
    return ComponentPredictor()


@pytest.fixture(scope="module")
def catalog():
    return FeatureCatalog(DEFAULT_PREPARED)


@pytest.fixture
def client(predictor, catalog, tmp_path):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "shopping_results": [
                    {
                        "title": "MSI GeForce RTX 3060 Ti 8GB Graphics Card",
                        "source": "Test store",
                        "price": "C$349.00",
                        "extracted_price": 349,
                        "link": "https://example.com/gpu",
                        "thumbnail": "javascript:alert(1)",
                    }
                ]
            },
        )
    )
    search = SerpAPIClient("test-secret", tmp_path, transport)
    with TestClient(
        create_app(predictor, search, catalog, pool_root=tmp_path / "candidate_pools")
    ) as instance:
        yield instance


def test_prediction_uses_saved_models_and_matches_cli_example(client, predictor):
    example = predictor.example()
    response = client.post("/api/predict", json=example)
    assert response.status_code == 200
    actual = response.json()
    expected = json.loads(
        (predictor.bundle / "examples/balanced_compute.json").read_text()
    )
    assert actual["total_performance_score"] == pytest.approx(
        expected["total_performance_score"]
    )
    assert actual["total_performance_interval_90"]["lower"] < actual[
        "total_performance_score"
    ] < actual["total_performance_interval_90"]["upper"]
    assert actual["component_predictions"]["gpu_compute"]["uncertainty"][
        "confidence"
    ] == 0.9
    assert len(actual["component_predictions"]) == 10
    assert actual["example_only"] is True
    # Returned data cannot mutate the memoized model result on subsequent requests.
    actual["component_predictions"]["cpu_single"]["value"] = 0
    again = client.post("/api/predict", json=example).json()
    assert again["component_predictions"]["cpu_single"]["value"] > 0


def test_api_preserves_constraint_gates_and_price_currency_separation(
    client, predictor
):
    example = predictor.example()
    example["compatibility"]["psu"] = None
    example["selections"] = {
        "CPU": {"title": "CPU", "price": 200, "currency": "CAD"},
        "GPU": {"title": "GPU", "price": 300, "currency": "USD"},
    }
    result = client.post("/api/predict", json=example).json()
    assert result["status"] == "UNVERIFIED_CONSTRAINTS"
    assert result["total_performance_score"] is None
    assert len(result["price_totals"]) == 2
    example["compatibility"]["psu"] = True
    example["available"]["ram_gb"] = 8
    assert client.post("/api/predict", json=example).json()["status"] == "INFEASIBLE"


@pytest.mark.parametrize(
    "change",
    [
        "unknown_feature",
        "wrong_unit",
        "boolean_feature",
        "string_check",
        "unknown_profile",
    ],
)
def test_invalid_feature_and_constraint_payloads_return_422(client, predictor, change):
    example = copy.deepcopy(predictor.example())
    if change == "unknown_feature":
        example["features"]["GPU"]["target"] = 99999
    elif change == "wrong_unit":
        example["features"]["GPU"]["bandwidth_gbs"] = "500 bananas"
    elif change == "boolean_feature":
        example["features"]["GPU"]["vram_gb"] = True
    elif change == "string_check":
        example["compatibility"]["psu"] = "true"
    else:
        example["profile"] = "gaming_fps"
    assert client.post("/api/predict", json=example).status_code == 422


def test_unknown_hardware_can_use_manual_features_without_model_names(
    client, predictor
):
    example = predictor.example()
    example["features"]["GPU"]["vendor"] = "new_vendor"
    result = client.post("/api/predict", json=example).json()
    assert result["component_predictions"]["gpu_compute"]["value"] > 0
    assert (
        "unseen_category:vendor"
        in result["component_predictions"]["gpu_compute"]["input_warnings"]
    )


def test_search_normalizes_prices_resolves_specs_and_never_exposes_keys(client):
    response = client.get(
        "/api/search", params={"component": "GPU", "q": "RTX 3060", "country": "ca"}
    )
    assert response.status_code == 200
    data = response.json()
    item = data["results"][0]
    assert item["price"] == 349 and item["currency"] == "CAD"
    assert item["thumbnail"] is None
    assert item["specification_match"]["candidate"]["features"]["vram_gb"] == 8
    assert "test-secret" not in response.text and "api_key" not in response.text
    assert (
        client.get(
            "/api/search", params={"component": "GPU", "q": "RTX 3060", "country": "ca"}
        ).json()["cached"]
        is True
    )


def test_local_specification_catalog_is_exposed_read_only(client):
    stats = client.get("/api/specifications/stats")
    assert stats.status_code == 200
    assert stats.json()["records"] == 0
    search = client.get("/api/specifications", params={"component": "GPU"})
    assert search.status_code == 200
    assert search.json() == {
        "source": "local_evidence_backed_sqlite_catalog",
        "results": [],
    }


def test_candidate_pool_plan_uses_safe_defaults_and_fixed_call_budget(client):
    response = client.post("/api/candidate-pools/plan", json={"budget": 2000})
    assert response.status_code == 200
    plan = response.json()
    assert plan["request"] == {
        "budget": 2000.0,
        "country": "ca",
        "location": None,
        "currency": "CAD",
        "profile": "balanced_compute",
        "condition": "new",
        "minimums": {"ram_gb": 16.0, "vram_gb": 0.0, "storage_gb": 500.0},
    }
    assert plan["required_components"] == [
        "CPU",
        "GPU",
        "Motherboard",
        "RAM",
        "SSD",
        "PSU",
        "Case",
        "Cooler",
    ]
    assert len(plan["searches"]) == 16
    assert plan["listing_search_calls"] == 16
    assert plan["estimated_max_serpapi_calls"] == 48
    assert plan["fallback_search_calls"] == 8
    assert plan["product_detail_calls"] == 24
    assert plan["open_icecat_calls"] == 24
    assert all(
        isinstance(row["min_price"], int) and isinstance(row["max_price"], int)
        for row in plan["searches"]
    )
    assert all(
        sum(row["component"] == component for row in plan["searches"]) == 2
        for component in plan["required_components"]
    )
    ram_searches = [row for row in plan["searches"] if row["component"] == "RAM"]
    assert [row["query"] for row in ram_searches] == [
        "desktop DDR4 memory kit 16GB new",
        "desktop DDR5 memory kit 16GB new",
    ]
    assert ram_searches[0]["min_price"] == ram_searches[1]["min_price"]
    assert ram_searches[0]["max_price"] == ram_searches[1]["max_price"]
    assert {
        row["query"] for row in plan["searches"] if row["component"] == "SSD"
    } == {"NVMe SSD 500GB new", "NVMe SSD 1TB new"}


@pytest.mark.parametrize(
    "payload",
    [
        {"budget": 0},
        {"budget": 2000, "country": "uk"},
        {"budget": 2000, "profile": "gaming_fps"},
    ],
)
def test_candidate_pool_plan_rejects_invalid_inputs(client, payload):
    assert client.post("/api/candidate-pools/plan", json=payload).status_code == 422


def test_candidate_pool_collection_reports_actual_api_calls_and_ea_gate(
    client, tmp_path
):
    response = client.post("/api/candidate-pools", json={"budget": 2000})
    assert response.status_code == 202
    created = response.json()
    assert created["plan"]["estimated_max_serpapi_calls"] == 48
    assert created["plan"]["product_detail_calls"] == 24
    assert created["plan"]["open_icecat_calls"] == 24

    # TestClient waits for FastAPI background tasks, so the snapshot is complete.
    status = client.get(f"/api/candidate-pools/{created['pool_id']}").json()
    assert status["status"] == "COLLECTED"
    assert status["progress"] == {"completed_searches": 16, "total_searches": 16}
    assert status["api_calls"]["fallback_search_requests"] == 5
    assert status["api_calls"]["new_serpapi_calls"] == 21
    assert status["api_calls"]["provider_request_attempts"] == 21
    assert status["api_calls"]["successful_new_calls"] == 21
    assert status["api_calls"]["failed_provider_calls"] == 0
    assert status["api_calls"]["cache_hits"] == 0
    assert status["api_calls"]["product_detail_calls"] == 0
    assert status["api_calls"]["product_detail_requests"] == 0
    assert status["ready_for_ea"] is False
    assert "NSGA-II" in status["next_step"]
    directory = tmp_path / "candidate_pools" / created["pool_id"]
    assert (directory / "plan.json").is_file()
    assert (directory / "pool.json").is_file()
    assert (directory / "status.json").is_file()

    # Repeating an identical collection reuses primary and fallback searches.
    repeated = client.post("/api/candidate-pools", json={"budget": 2000}).json()
    repeated_status = client.get(f"/api/candidate-pools/{repeated['pool_id']}").json()
    assert repeated_status["api_calls"]["new_serpapi_calls"] == 0
    assert repeated_status["api_calls"]["cache_hits"] == 21

    filtered = client.post(
        "/api/candidate-pools",
        json={"budget": 2000, "minimums": {"vram_gb": 16}},
    ).json()
    filtered_status = client.get(f"/api/candidate-pools/{filtered['pool_id']}").json()
    assert filtered_status["candidate_counts"]["GPU"] == 0
    # The minimum VRAM is now included in both GPU discovery queries, so those
    # two searches correctly receive distinct cache keys; unchanged categories
    # still reuse their cached searches.
    assert filtered_status["api_calls"]["cache_hits"] >= 19
    assert filtered_status["api_calls"]["new_serpapi_calls"] <= 3


def test_compatibility_validation_endpoint(client):
    response = client.post(
        "/api/compatibility/validate",
        json={
            "parts": {
                "CPU": {"model": "CPU X", "socket": "AM5", "tdp_w": 65},
                "Motherboard": {"socket": "LGA1700"},
            }
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "INCOMPATIBLE"
    assert "socket.cpu_motherboard" in result["failures"]


def test_candidate_pool_optimization_endpoint_persists_diagnostics(client):
    created = client.post("/api/candidate-pools", json={"budget": 2000}).json()
    pool_id = created["pool_id"]
    response = client.post(
        f"/api/candidate-pools/{pool_id}/optimization",
        json={"population_size": 16, "generations": 5, "seed": 7},
    )
    assert response.status_code == 202
    status = client.get(
        f"/api/candidate-pools/{pool_id}/optimization/status"
    ).json()
    assert status["status"] in {
        "COMPLETED",
        "NO_FEASIBLE_BUILDS",
        "BLOCKED_MISSING_COMPONENT_CANDIDATES",
    }
    result = client.get(
        f"/api/candidate-pools/{pool_id}/optimization"
    ).json()
    assert result["optimizer_version"] == "whole_pc_nsga2_v1"
    assert result["evaluated_unique_builds"] >= 0
    assert "diagnostics" in result


def test_optimizer_request_bounds_total_work(client):
    response = client.post(
        "/api/candidate-pools/pool_20261105_0123456789abcdef/optimization",
        json={"population_size": 256, "generations": 200},
    )
    assert response.status_code == 422


def test_reference_matching_distinguishes_suffix_variants_and_systems(catalog):
    ti = catalog.match("GPU", "MSI GeForce RTX3060Ti 8GB Graphics Card")
    assert ti["candidate"]["name"] == "geforce rtx 3060 ti"
    assert catalog.match("GPU", "RTX 3060 Super Unknown GPU")["candidate"] is None
    assert (
        catalog.match("GPU", "Gaming PC RTX 3060 12GB")["status"] == "SYSTEM_OR_BUNDLE"
    )
    assert catalog.match("GPU", "GeForce RTX 3060 64GB")["candidate"] is None


def test_provider_errors_redact_request_urls_and_secrets(tmp_path):
    def broken(request):
        raise httpx.ConnectError(f"Unable to fetch {request.url}", request=request)

    search = SerpAPIClient("private-test-secret", tmp_path, httpx.MockTransport(broken))
    with pytest.raises(SearchError) as error:
        search.search("RTX 3060", "GPU")
    assert "private-test-secret" not in str(error.value)
    assert "api_key" not in str(error.value)
    assert error.value.status_code == 502
    assert error.value.provider_attempted is True
    assert safe_url("http://[invalid") is None


def test_search_sends_integer_price_filters_to_provider(tmp_path):
    observed = {}

    def capture(request):
        observed.update(request.url.params)
        return httpx.Response(200, json={"shopping_results": []})

    search = SerpAPIClient(
        "test-key", tmp_path, httpx.MockTransport(capture), cache_seconds=0
    )
    search.search(
        "desktop performance new",
        "CPU",
        min_price=224.0,
        max_price=1008.9,
        sort_by=1,
    )
    assert observed["min_price"] == "224"
    assert observed["max_price"] == "1008"
    with pytest.raises(SearchError):
        search.search("desktop", "CPU", min_price=0.1, max_price=0.9)


def test_provider_success_with_no_results_is_not_reported_as_an_error(tmp_path):
    search = SerpAPIClient(
        "test-key",
        tmp_path,
        httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "error": "Google hasn't returned any results for this query.",
                    "search_metadata": {"status": "Success"},
                },
            )
        ),
    )
    result = search.search("NVMe new", "SSD", min_price=84, max_price=336)
    assert result["results"] == []
    assert result["cached"] is False


def test_quota_errors_are_reported_and_not_cached(tmp_path):
    search = SerpAPIClient(
        "test-key",
        tmp_path,
        httpx.MockTransport(
            lambda request: httpx.Response(429, json={"error": "private detail"})
        ),
    )
    with pytest.raises(SearchError) as error:
        search.search("RTX 3060", "GPU")
    assert error.value.status_code == 429
    assert error.value.provider_attempted is True
    assert not list(tmp_path.glob("*.json"))


def test_nonfinite_json_payload_returns_readable_validation_error(client):
    response = client.post(
        "/api/predict",
        content='{"features":{"GPU":{"vram_gb":NaN}}}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]
    assert "NaN" not in response.text


def test_missing_search_credentials_do_not_trigger_a_network_request(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("SERPAPI_KEY", "")
    monkeypatch.setenv("SERPAPI_API_KEY", "")
    search = SerpAPIClient(cache_dir=tmp_path)
    assert search.configured is False
    with pytest.raises(SearchError) as error:
        search.search("RTX 3060", "GPU")
    assert error.value.code == "SEARCH_NOT_CONFIGURED"


def test_boolean_capacity_is_not_treated_as_a_size(client, predictor):
    example = predictor.example()
    example["required"]["ram_gb"] = True
    assert client.post("/api/predict", json=example).status_code == 422
