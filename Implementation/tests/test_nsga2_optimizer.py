from Implementation.src.optimizer.nsga2_optimizer import optimize_pool


def measurement(value):
    return {
        "value": value,
        "reference": 100.0,
        "higher_is_better": True,
        "context_signature": "fixed",
        "reference_context_signature": "fixed",
        "reference_set_id": "release:production",
        "status": "EXPERIMENTAL_PREDICTION",
        "lower_90": value * 0.8,
        "upper_90": value * 1.2,
        "conservative_lower_90": value * 0.7,
        "conservative_upper_90": value * 1.3,
        "uncertainty_confidence": 0.9,
        "uncertainty_status": "EXPERIMENTAL_RETROSPECTIVE_SPLIT_CONFORMAL",
    }


def candidate(component, number, features, price, predictions=None):
    return {
        "id": f"{component}-{number}",
        "component": component,
        "name": f"{component} {number}",
        "features": features,
        "predictions": {"component_predictions": predictions or {}},
        "offers": [
            {
                "price": price,
                "currency": "CAD",
                "merchant": "Example merchant",
                "url": f"https://example.com/{component}/{number}",
            }
        ],
        "specification_status": "COMPLETE",
    }


def complete_pool():
    rows = [
        candidate(
            "CPU",
            0,
            {"model": "CPU A", "socket": "AM5", "tdp_w": 65},
            200,
            {"cpu_single": measurement(100), "cpu_multi": measurement(100)},
        ),
        candidate(
            "CPU",
            1,
            {"model": "CPU B", "socket": "AM5", "tdp_w": 105},
            400,
            {"cpu_single": measurement(150), "cpu_multi": measurement(180)},
        ),
        candidate(
            "GPU",
            0,
            {
                "interface": "PCIe x16",
                "length_mm": 250,
                "slots": 2,
                "board_power_w": 150,
                "recommended_psu_w": 650,
                "required_power_connectors": {"PCIe 8-pin": 1},
                "vram_gb": 8,
            },
            300,
            {"gpu_compute": measurement(100)},
        ),
        candidate(
            "GPU",
            1,
            {
                "interface": "PCIe x16",
                "length_mm": 300,
                "slots": 3,
                "board_power_w": 250,
                "recommended_psu_w": 750,
                "required_power_connectors": {"12VHPWR": 1},
                "vram_gb": 16,
            },
            600,
            {"gpu_compute": measurement(200)},
        ),
        candidate(
            "Motherboard",
            0,
            {
                "socket": "AM5",
                "supported_cpu_models": ["CPU A", "CPU B"],
                "memory_types": ["DDR5"],
                "max_memory_gb": 128,
                "memory_slots": 4,
                "form_factor": "ATX",
                "pcie_x16_slots": 1,
                "storage_interfaces": ["M.2 NVMe"],
                "required_power_connectors": {"EPS 8-pin": 1},
            },
            180,
        ),
        candidate(
            "RAM",
            0,
            {"memory_type": "DDR5", "capacity_gb": 32, "module_count": 2},
            100,
        ),
        candidate(
            "SSD", 0, {"interface": "M.2 NVMe", "capacity_gb": 1000}, 100
        ),
        candidate(
            "PSU",
            0,
            {
                "wattage": 850,
                "form_factor": "ATX",
                "power_connectors": {
                    "12VHPWR": 1,
                    "PCIe 8-pin": 2,
                    "EPS 8-pin": 2,
                },
            },
            130,
        ),
        candidate(
            "Case",
            0,
            {
                "motherboard_form_factors": ["ATX"],
                "psu_form_factors": ["ATX"],
                "max_gpu_length_mm": 360,
                "max_gpu_slots": 4,
                "max_cooler_height_mm": 170,
            },
            100,
        ),
        candidate(
            "Cooler",
            0,
            {
                "supported_sockets": ["AM5"],
                "height_mm": 150,
                "cooling_capacity_w": 200,
            },
            60,
        ),
    ]
    return {
        "pool_id": "pool_20261105_0123456789abcdef",
        "request": {
            "budget": 1600,
            "currency": "CAD",
            "profile": "balanced_compute",
            "minimums": {"ram_gb": 16, "vram_gb": 0, "storage_gb": 500},
        },
        "candidates": rows,
    }


def test_nsga2_returns_only_verified_budget_feasible_pareto_builds():
    result = optimize_pool(
        complete_pool(),
        {"population_size": 16, "generations": 5, "seed": 7, "max_results": 20},
    )
    assert result["status"] == "COMPLETED"
    assert result["algorithm"] == "NSGA-II"
    assert result["combination_space"] == 4
    assert result["evaluated_unique_builds"] == 4
    assert result["compatible_builds_found"] == 3
    assert result["pareto_builds_found"] == 3
    assert set(result["highlights"]) == {
        "lowest_price",
        "highest_performance",
        "best_value",
        "lowest_uncertainty",
    }
    for build in result["recommendations"]:
        assert build["verification_status"] == "COMPATIBLE"
        assert build["total_price"] <= 1600
        assert build["equal_weight_sensitivity_score"] is not None
        assert set(build["parts"]) == {
            "CPU",
            "GPU",
            "Motherboard",
            "RAM",
            "SSD",
            "PSU",
            "Case",
            "Cooler",
        }


def test_missing_component_candidates_block_optimization_cleanly():
    pool = complete_pool()
    pool["candidates"] = [
        row for row in pool["candidates"] if row["component"] != "Cooler"
    ]
    result = optimize_pool(pool)
    assert result["status"] == "BLOCKED_MISSING_COMPONENT_CANDIDATES"
    assert result["missing_components"] == ["Cooler"]
    assert result["evaluated_unique_builds"] == 0
    assert result["recommendations"] == []


def test_unknown_compatibility_is_never_returned_as_a_recommendation():
    pool = complete_pool()
    for row in pool["candidates"]:
        if row["component"] == "PSU":
            row["features"].pop("power_connectors")
    result = optimize_pool(
        pool,
        {"population_size": 16, "generations": 5, "seed": 7, "max_results": 20},
    )
    assert result["status"] == "BLOCKED_MISSING_COMPONENT_CANDIDATES"
    assert result["missing_components"] == ["PSU"]
    assert result["compatible_builds_found"] == 0
    assert result["recommendations"] == []
    assert result["excluded_incomplete_candidate_counts"]["PSU"] == 1
