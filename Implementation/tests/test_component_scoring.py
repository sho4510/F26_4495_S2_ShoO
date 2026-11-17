import copy

import pytest

from Implementation.src.scorer.component_scoring import (
    CAPACITIES,
    COMPATIBILITY,
    PROFILES,
    aggregate,
    relative_score,
    score_build,
)


def measurement(value=100, reference=100, higher=True):
    return {
        "value": value,
        "reference": reference,
        "higher_is_better": higher,
        "context_signature": "fixed benchmark/version/settings",
        "reference_context_signature": "fixed benchmark/version/settings",
        "reference_set_id": "release_one:seed_one",
        "status": "EXPERIMENTAL_PREDICTION",
    }


def build():
    return {
        "metrics": {
            m: measurement(higher=m != "ram_latency")
            for m in PROFILES["full_components_experimental"]
        },
        "compatibility": {k: True for k in COMPATIBILITY},
        "available": {k: 32 for k in CAPACITIES},
        "required": {k: 16 for k in CAPACITIES},
    }


def test_reference_scores_and_inverse_latency_are_unit_invariant():
    assert relative_score(measurement(200, 100)) == 200
    assert relative_score(measurement(0.2, 0.1)) == 200
    assert relative_score(measurement(50, 100, False)) == 200
    assert score_build(build())["total_performance_score"] == 100


def test_improvement_in_one_part_is_weighted_and_monotonic():
    candidate = build()
    candidate["metrics"]["gpu_compute"] = measurement(400, 100)
    assert score_build(candidate)["total_performance_score"] == pytest.approx(200)
    assert aggregate({"a": 400, "b": 100}, {"a": 0.25, "b": 0.75}) == pytest.approx(
        100 * 4**0.25
    )


def test_workload_weights_are_primary_and_equal_weights_are_sensitivity_only():
    candidate = build()
    candidate["metrics"]["gpu_compute"] = measurement(400, 100)
    result = score_build(candidate, "balanced_compute")
    assert result["total_performance_score"] == pytest.approx(200)
    assert result["equal_weight_sensitivity_score"] == pytest.approx(
        100 * 4 ** (1 / 3)
    )
    assert result["weights"] == PROFILES["balanced_compute"]
    assert result["equal_weight_sensitivity_weights"] == {
        "cpu_single": pytest.approx(1 / 3),
        "cpu_multi": pytest.approx(1 / 3),
        "gpu_compute": pytest.approx(1 / 3),
    }


def test_ramspeed_is_optional_until_an_experimental_model_is_deployed():
    candidate = build()
    result = score_build(candidate, "full_components_experimental")
    assert result["component_scores"]["RAM_with_ramspeed_experimental"] is None
    candidate["metrics"]["ram_ramspeed_experimental"] = measurement()
    result = score_build(candidate, "full_components_experimental")
    assert result["component_scores"]["RAM_with_ramspeed_experimental"] == pytest.approx(
        100
    )


@pytest.mark.parametrize("case", ["capacity", "incompatible", "unknown"])
def test_failed_or_unverified_constraints_prevent_recommendation(case):
    candidate = build()
    if case == "capacity":
        candidate["available"]["ram_gb"] = 8
    elif case == "incompatible":
        candidate["compatibility"]["socket"] = False
    else:
        candidate["compatibility"]["psu"] = "true"
    assert score_build(candidate)["total_performance_score"] is None


def test_missing_metrics_do_not_silently_change_weights():
    candidate = build()
    del candidate["metrics"]["gpu_compute"]
    result = score_build(candidate)
    assert result["total_performance_score"] is None
    assert result["missing_weighted_metrics"] == ["gpu_compute"]
    assert result["weights"] == PROFILES["balanced_compute"]


def test_conditions_and_reference_releases_must_match():
    candidate = build()
    candidate["metrics"]["gpu_compute"]["reference_context_signature"] = "another API"
    assert score_build(candidate)["total_performance_score"] is None
    candidate = build()
    candidate["metrics"]["gpu_compute"]["reference_set_id"] = "another release"
    assert score_build(candidate)["status"] == "INCONSISTENT_REFERENCE_SET"


def test_capacity_does_not_reward_excess_and_zero_vram_can_be_explicit():
    candidate = build()
    candidate["available"]["ram_gb"] *= 4
    assert score_build(candidate)["total_performance_score"] == 100
    candidate["available"]["vram_gb"] = 0
    candidate["required"]["vram_gb"] = 0
    assert score_build(candidate, "cpu_compute")["total_performance_score"] == 100


def test_invalid_weights_and_nonpositive_performance_are_rejected():
    with pytest.raises(ValueError):
        aggregate({"a": 100}, {"a": 0.9})
    for value in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises((TypeError, ValueError)):
            relative_score(measurement(value))
    original = build()
    before = copy.deepcopy(original)
    score_build(original)
    assert original == before


def test_latency_direction_cannot_accidentally_reward_more_delay():
    candidate = build()
    candidate["metrics"]["ram_latency"]["higher_is_better"] = True
    result = score_build(candidate, "full_components_experimental")
    assert result["total_performance_score"] is None
    assert "ram_latency" in result["metric_errors"]


def test_prediction_intervals_are_normalized_and_latency_direction_is_inverted():
    candidate = build()
    for row in candidate["metrics"].values():
        row.update(
            {
                "lower_90": 80,
                "upper_90": 125,
                "conservative_lower_90": 70,
                "conservative_upper_90": 140,
                "uncertainty_confidence": 0.9,
                "uncertainty_status": "EXPERIMENTAL_RETROSPECTIVE_SPLIT_CONFORMAL",
            }
        )
    result = score_build(candidate, "full_components_experimental")
    interval = result["metric_score_intervals_90"]["gpu_compute"]
    assert interval == {
        "lower": 80,
        "point": 100,
        "upper": 125,
        "confidence": 0.9,
        "status": "EXPERIMENTAL_RETROSPECTIVE_SPLIT_CONFORMAL",
    }
    latency = result["metric_score_intervals_90"]["ram_latency"]
    assert latency["lower"] == 80
    assert latency["upper"] == 125
    assert result["total_performance_interval_90"]["lower"] < 100
    assert result["total_performance_interval_90"]["upper"] > 100
