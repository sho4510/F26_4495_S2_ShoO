"""Generate, verify, and optimize whole-PC combinations with NSGA-II.

Every evaluated chromosome selects exactly one candidate from each required
component category. The deterministic compatibility validator remains the sole
authority for compatibility: UNKNOWN is infeasible, not a soft pass.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from Implementation.src.compatibility.validator import (
    CHECK_KEYS,
    REQUIRED_PARTS,
    validate_build,
)
from Implementation.src.scorer.component_scoring import PROFILES, score_build

OPTIMIZER_VERSION = "whole_pc_nsga2_v1"


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _capacity(features: dict, *names: str) -> float | None:
    for name in names:
        value = _number(features.get(name))
        if value is not None:
            return value
    return None


def _offer_observation_time(offer: dict) -> float | None:
    value = offer.get("price_observed_at")
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            return None
        timestamp = moment.timestamp()
        return timestamp if timestamp <= datetime.now(UTC).timestamp() else None
    except (ValueError, OverflowError, OSError):
        return None


def _offer(candidate: dict, currency: str) -> dict | None:
    latest = {}
    for index, offer in enumerate(candidate.get("offers", [])):
        if (
            _number(offer.get("price")) is None
            or (offer.get("currency") or currency) != currency
            or offer.get("currency_source") == "market_inferred_unverified"
        ):
            continue
        # Keep the latest observation of the same listing before checking stock
        # or price. An older cheap price must not revive a sold-out listing.
        url = offer.get("url")
        key = (url, offer.get("merchant"), currency) if url else (None, index)
        current = latest.get(key)
        observed = _offer_observation_time(offer)
        current_observed = _offer_observation_time(current) if current else None
        if current is None or (
            observed is not None
            and (current_observed is None or observed > current_observed)
        ):
            latest[key] = offer
    offers = [
        offer
        for offer in latest.values()
        if str(offer.get("availability") or "").casefold()
        not in {"out_of_stock", "outofstock", "discontinued"}
    ]
    if not offers:
        return None
    now = datetime.now(UTC).timestamp()
    recent = [
        offer
        for offer in offers
        if (observed := _offer_observation_time(offer)) is not None
        and 0 <= now - observed <= 24 * 60 * 60
    ]
    if recent:
        offers = recent
    return min(
        offers,
        key=lambda item: (
            float(item["price"]),
            str(item.get("merchant") or ""),
            str(item.get("url") or ""),
        ),
    )


REQUIRED_CANDIDATE_FIELDS = {
    "CPU": ("model", "socket", "tdp_w"),
    "Motherboard": (
        "socket",
        "supported_cpu_models",
        "memory_types",
        "max_memory_gb",
        "memory_slots",
        "form_factor",
        "pcie_x16_slots",
        "storage_interfaces",
        "required_power_connectors",
    ),
    "RAM": ("memory_type", "capacity_gb", "module_count"),
    "SSD": ("interface", "capacity_gb"),
    "PSU": ("wattage", "form_factor", "power_connectors"),
    "Case": (
        "motherboard_form_factors",
        "psu_form_factors",
        "max_gpu_length_mm",
        "max_gpu_slots",
        "max_cooler_height_mm",
    ),
    "Cooler": ("supported_sockets", "height_mm"),
}


def _has_required_evidence(component: str, features: dict) -> bool:
    return not _missing_required_evidence(component, features)


def _missing_required_evidence(component: str, features: dict) -> list[str]:
    missing = [
        name
        for name in REQUIRED_CANDIDATE_FIELDS.get(component, ())
        if not features.get(name)
    ]
    if component == "GPU":
        required = (
            "interface",
            "length_mm",
            "slots",
            "required_power_connectors",
            "vram_gb",
        )
        missing.extend(name for name in required if not features.get(name))
        if not any(
            features.get(name)
            for name in ("board_power_w", "tdp_w", "recommended_psu_w")
        ):
            missing.append("board_power_w_or_tdp_w_or_recommended_psu_w")
    return list(dict.fromkeys(missing))


def _has_required_predictions(component: str, candidate: dict, profile: str) -> bool:
    return not _missing_required_predictions(component, candidate, profile)


def _missing_required_predictions(
    component: str, candidate: dict, profile: str
) -> list[str]:
    metric_component = {
        metric: "CPU"
        if metric.startswith("cpu_")
        else "GPU"
        if metric.startswith("gpu_")
        else "RAM"
        if metric.startswith("ram_")
        else "SSD"
        if metric.startswith("ssd_")
        else "HDD"
        for metric in PROFILES[profile]
    }
    required = {
        metric
        for metric, weight in PROFILES[profile].items()
        if weight > 0 and metric_component[metric] == component
    }
    predictions = candidate.get("predictions", {}).get("component_predictions", {})
    missing = []
    for metric in sorted(required):
        prediction = predictions.get(metric, {})
        if prediction.get("status") == "EXPERIMENTAL_PREDICTION":
            continue
        missing.append(f"prediction:{metric}")
        reason = str(prediction.get("reason") or "")
        prefix = "Specify categorical condition/feature:"
        if reason.startswith(prefix):
            missing.append(f"model_input:{reason.removeprefix(prefix).strip()}")
    return missing


def candidate_readiness_report(pool: dict) -> dict:
    """Explain which collected candidates can safely enter the EA."""

    currency = pool["request"]["currency"]
    profile = pool["request"]["profile"]
    collected = Counter()
    eligible = Counter()
    missing = {component: Counter() for component in REQUIRED_PARTS}

    for candidate in pool.get("candidates", []):
        component = candidate.get("component")
        features = candidate.get("features")
        if component not in missing or not isinstance(features, dict):
            continue
        collected[component] += 1
        reasons = _missing_required_evidence(component, features)
        reasons.extend(_missing_required_predictions(component, candidate, profile))
        if _offer(candidate, currency) is None:
            reasons.append("priced_offer")
        if reasons:
            missing[component].update(dict.fromkeys(reasons, 1))
        else:
            eligible[component] += 1

    components = {}
    for component in REQUIRED_PARTS:
        components[component] = {
            "collected": collected[component],
            "eligible": eligible[component],
            "excluded": collected[component] - eligible[component],
            "most_common_missing_requirements": [
                {"field": field, "count": count}
                for field, count in missing[component].most_common(8)
            ],
        }
    missing_components = [
        component for component in REQUIRED_PARTS if eligible[component] == 0
    ]
    return {
        "ready": not missing_components,
        "profile": profile,
        "missing_components": missing_components,
        "components": components,
    }


def prepare_candidates(
    pool: dict,
) -> tuple[dict[str, list[dict]], list[str], dict[str, int]]:
    """Keep only candidates that can satisfy every hard EA gate.

    A part missing a field that the validator always requires can never become a
    feasible chromosome. Removing it before NSGA-II dramatically improves the
    search without weakening compatibility policy.
    """

    currency = pool["request"]["currency"]
    profile = pool["request"]["profile"]
    grouped = {component: [] for component in REQUIRED_PARTS}
    excluded = Counter()
    for candidate in pool.get("candidates", []):
        component = candidate.get("component")
        if component not in grouped or not isinstance(candidate.get("features"), dict):
            continue
        if not _has_required_evidence(component, candidate["features"]):
            excluded[component] += 1
            continue
        if not _has_required_predictions(component, candidate, profile):
            excluded[component] += 1
            continue
        selected_offer = _offer(candidate, currency)
        if selected_offer is None:
            continue
        grouped[component].append(
            {
                **candidate,
                "selected_offer": selected_offer,
                "selected_price": float(selected_offer["price"]),
            }
        )
    for component, rows in grouped.items():
        rows.sort(key=lambda row: (row["selected_price"], row["name"], row["id"]))
    return (
        grouped,
        [component for component, rows in grouped.items() if not rows],
        {component: excluded[component] for component in REQUIRED_PARTS},
    )


def _availability(parts: dict[str, dict]) -> dict[str, float | None]:
    return {
        "ram_gb": _capacity(
            parts["RAM"]["features"], "capacity_gb", "capacity_reported"
        ),
        "vram_gb": _capacity(parts["GPU"]["features"], "vram_gb"),
        "storage_gb": _capacity(
            parts["SSD"]["features"], "capacity_gb", "capacity_reported"
        ),
    }


def _capacity_violation(available: dict, required: dict) -> float:
    violation = 0.0
    for name, minimum in required.items():
        minimum = float(minimum)
        if minimum <= 0:
            continue
        value = available.get(name)
        if value is None:
            violation += 1.0
        elif value < minimum:
            violation += (minimum - value) / max(minimum, 1.0)
    return violation


def _metrics(parts: dict[str, dict]) -> dict:
    metrics = {}
    for candidate in parts.values():
        rows = candidate.get("predictions", {}).get("component_predictions", {})
        if isinstance(rows, dict):
            metrics.update(rows)
    return metrics


def _uncertainty_ratio(scored: dict) -> float:
    interval = scored.get("total_performance_interval_90")
    point = scored.get("total_performance_score")
    if not interval or not _number(point) or point == 0:
        return 1_000.0
    lower, upper = _number(interval.get("lower")), _number(interval.get("upper"))
    if lower is None or upper is None or upper < lower:
        return 1_000.0
    return (upper - lower) / point


def _public_part(candidate: dict) -> dict:
    offer = candidate["selected_offer"]
    observed = offer.get("price_observed_at")
    price_status = "unknown"
    if isinstance(observed, str):
        try:
            timestamp = datetime.fromisoformat(observed)
            if timestamp.tzinfo is not None:
                age = (datetime.now(UTC) - timestamp).total_seconds()
                if age >= 0:
                    price_status = "recent" if age <= 24 * 60 * 60 else "stale"
        except ValueError:
            pass
    return {
        "id": candidate["id"],
        "name": candidate["name"],
        "price": candidate["selected_price"],
        "currency": offer.get("currency"),
        "merchant": offer.get("merchant"),
        "url": offer.get("url"),
        "price_observed_at": offer.get("price_observed_at"),
        "price_status": price_status,
        "availability": offer.get("availability", "unknown"),
        "condition": offer.get("condition") or "unknown",
        "identifiers": candidate.get("identifiers", {}),
        "features": candidate["features"],
        "specification_status": candidate.get("specification_status"),
    }


class WholePCProblem(ElementwiseProblem):
    """Categorical whole-PC search problem evaluated through shared project code."""

    def __init__(self, candidates: dict[str, list[dict]], pool: dict):
        self.components = list(REQUIRED_PARTS)
        self.candidates = candidates
        self.pool = pool
        self.budget = float(pool["request"]["budget"])
        self.currency = pool["request"]["currency"]
        self.profile = pool["request"]["profile"]
        self.required = dict(pool["request"]["minimums"])
        self.cache: dict[tuple[int, ...], dict] = {}
        super().__init__(
            n_var=len(self.components),
            n_obj=3,
            n_ieq_constr=4,
            xl=np.zeros(len(self.components), dtype=int),
            xu=np.array(
                [len(candidates[name]) - 1 for name in self.components], dtype=int
            ),
            vtype=int,
        )

    def evaluate_vector(self, vector: Any) -> dict:
        key = tuple(
            min(max(int(value), 0), len(self.candidates[component]) - 1)
            for component, value in zip(self.components, vector)
        )
        if key in self.cache:
            return self.cache[key]
        parts = {
            component: self.candidates[component][index]
            for component, index in zip(self.components, key)
        }
        total_price = sum(candidate["selected_price"] for candidate in parts.values())
        verifier_input = {
            "parts": {
                component: candidate["features"]
                for component, candidate in parts.items()
            }
        }
        verification = validate_build(verifier_input)
        gpu_offer = parts["GPU"].get("selected_offer", {})
        gpu_title = str(gpu_offer.get("title") or "").casefold()
        gpu_identifiers = parts["GPU"].get("identifiers", {})
        gpu_brand = str(gpu_identifiers.get("brand") or "").casefold()
        gpu_mpn = str(gpu_identifiers.get("mpn") or "").casefold()
        if not gpu_title or not gpu_brand or gpu_brand not in gpu_title or (
            gpu_mpn and gpu_mpn not in gpu_title
        ):
            verification["warnings"].append(
                "The GPU offer does not clearly identify the exact board variant; confirm the seller's model before relying on its dimensions or power connectors."
            )
        available = _availability(parts)
        compatibility_violation = float(
            len(verification["failures"]) + len(verification["missing_fields"])
        )
        capacity_violation = _capacity_violation(available, self.required)

        # Calculate performance independently of feasibility so NSGA-II has a
        # useful objective gradient; compatibility and capacity remain hard
        # constraints below and can never be hidden by a high score.
        performance_input = {
            "metrics": _metrics(parts),
            "compatibility": {name: True for name in CHECK_KEYS},
            "available": {name: value or 0 for name, value in available.items()},
            "required": {name: 0 for name in self.required},
        }
        scored = score_build(performance_input, self.profile)
        performance = _number(scored.get("total_performance_score"))
        performance_violation = 0.0 if performance and performance > 0 else 1.0
        uncertainty = _uncertainty_ratio(scored)
        constraints = [
            total_price / self.budget - 1.0,
            compatibility_violation,
            capacity_violation,
            performance_violation,
        ]
        objectives = [
            total_price / self.budget,
            -(performance or 0.0) / 100.0,
            uncertainty,
        ]
        feasible = all(value <= 1e-12 for value in constraints)
        build_id = hashlib.sha256(
            json.dumps(
                [(component, parts[component]["id"]) for component in self.components],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()[:20]
        result = {
            "vector": list(key),
            "build_id": build_id,
            "feasible": feasible,
            "objectives": objectives,
            "constraints": {
                "budget": constraints[0],
                "compatibility": constraints[1],
                "capacity": constraints[2],
                "performance": constraints[3],
            },
            "total_price": round(total_price, 2),
            "currency": self.currency,
            "performance_score": performance,
            "equal_weight_sensitivity_score": scored.get(
                "equal_weight_sensitivity_score"
            ),
            "performance_interval_90": scored.get("total_performance_interval_90"),
            "conservative_performance_interval_90": scored.get(
                "conservative_total_performance_interval_90"
            ),
            "relative_uncertainty_width": uncertainty,
            "verification_status": verification["status"],
            "verification": verification,
            "requires_manual_review": True,
            "score_status": scored["status"],
            "missing_weighted_metrics": scored["missing_weighted_metrics"],
            "available": available,
            "required": self.required,
        }
        if feasible:
            result["parts"] = {
                component: _public_part(candidate)
                for component, candidate in parts.items()
            }
            result["component_scores"] = scored["component_scores"]
            result["metric_scores"] = scored["metric_scores"]
        self.cache[key] = result
        return result

    def _evaluate(self, x, out, *args, **kwargs):
        evaluated = self.evaluate_vector(x)
        out["F"] = np.asarray(evaluated["objectives"], dtype=float)
        out["G"] = np.asarray(list(evaluated["constraints"].values()), dtype=float)


def _diagnostics(problem: WholePCProblem) -> dict:
    verification = Counter()
    failures = Counter()
    missing = Counter()
    score_statuses = Counter()
    constraint_violations = Counter()
    failure_examples = {}
    for row in problem.cache.values():
        verification[row["verification_status"]] += 1
        score_statuses[row["score_status"]] += 1
        failures.update(row["verification"]["failures"])
        missing.update(row["verification"]["missing_fields"])
        constraint_violations.update(
            name for name, value in row["constraints"].items() if value > 1e-12
        )
        for check in row["verification"].get("checks", {}).values():
            for clause in check.get("clauses", []):
                if clause.get("status") != "FAIL":
                    continue
                check_id = clause.get("id")
                if check_id and check_id not in failure_examples:
                    failure_examples[check_id] = {
                        "check": check_id,
                        "message": clause.get("message"),
                        "evidence": clause.get("evidence", {}),
                    }
    return {
        "verification_statuses": dict(verification),
        "score_statuses": dict(score_statuses),
        "constraint_violations": dict(constraint_violations),
        "most_common_failures": [
            {"check": name, "count": count} for name, count in failures.most_common(15)
        ],
        "most_common_missing_fields": [
            {"field": name, "count": count} for name, count in missing.most_common(20)
        ],
        "failure_examples": list(failure_examples.values())[:15],
    }


def _highlights(rows: list[dict]) -> dict:
    if not rows:
        return {}
    with_performance = [row for row in rows if row["performance_score"]]
    return {
        "lowest_price": min(rows, key=lambda row: row["total_price"])["build_id"],
        "highest_performance": max(
            with_performance, key=lambda row: row["performance_score"]
        )["build_id"],
        "best_value": max(
            with_performance,
            key=lambda row: row["performance_score"] / row["total_price"],
        )["build_id"],
        "lowest_uncertainty": min(
            rows, key=lambda row: row["relative_uncertainty_width"]
        )["build_id"],
    }


def optimize_pool(pool: dict, settings: dict | None = None) -> dict:
    """Run deterministic NSGA-II and return an auditable Pareto recommendation."""

    settings = {
        "population_size": 96,
        "generations": 60,
        "seed": 20261105,
        "max_results": 20,
        **(settings or {}),
    }
    candidates, missing_components, excluded_counts = prepare_candidates(pool)
    counts = {name: len(rows) for name, rows in candidates.items()}
    total_space = math.prod(counts.values()) if not missing_components else 0
    base = {
        "optimizer_version": OPTIMIZER_VERSION,
        "pool_id": pool.get("pool_id"),
        "created_at": datetime.now(UTC).isoformat(),
        "profile": pool["request"]["profile"],
        "budget": pool["request"]["budget"],
        "currency": pool["request"]["currency"],
        "settings": settings,
        "objectives": [
            {"name": "total_price", "direction": "minimize"},
            {"name": "predicted_workload_score", "direction": "maximize"},
            {"name": "relative_90_interval_width", "direction": "minimize"},
        ],
        "hard_constraints": [
            "total price <= budget",
            "validator status == COMPATIBLE",
            "minimum RAM/VRAM/storage capacities",
            "all workload-weighted performance metrics available",
        ],
        "candidate_counts": counts,
        "excluded_incomplete_candidate_counts": excluded_counts,
        "combination_space": total_space,
    }
    if missing_components:
        return {
            **base,
            "status": "BLOCKED_MISSING_COMPONENT_CANDIDATES",
            "missing_components": missing_components,
            "evaluated_unique_builds": 0,
            "compatible_builds_found": 0,
            "pareto_builds_found": 0,
            "recommendations": [],
            "highlights": {},
            "diagnostics": {},
        }

    problem = WholePCProblem(candidates, pool)
    population_size = min(int(settings["population_size"]), total_space)
    if total_space == 1:
        problem.evaluate_vector(np.zeros(len(REQUIRED_PARTS), dtype=int))
        algorithm_evaluations = 1
        algorithm_name = "EXACT_SINGLE_COMBINATION"
    else:
        sampling: object = IntegerRandomSampling()
        if total_space <= population_size:
            sampling = np.asarray(
                list(
                    itertools.product(*(range(counts[name]) for name in REQUIRED_PARTS))
                ),
                dtype=int,
            )
        algorithm = NSGA2(
            pop_size=max(2, population_size),
            sampling=sampling,
            crossover=SBX(prob=0.9, eta=15, repair=RoundingRepair()),
            mutation=PM(eta=20, repair=RoundingRepair()),
            eliminate_duplicates=True,
        )
        result = minimize(
            problem,
            algorithm,
            ("n_gen", int(settings["generations"])),
            seed=int(settings["seed"]),
            verbose=False,
        )
        algorithm_evaluations = int(result.algorithm.evaluator.n_eval)
        algorithm_name = "NSGA-II"

    feasible = [row for row in problem.cache.values() if row["feasible"]]
    if feasible:
        front = NonDominatedSorting().do(
            np.asarray([row["objectives"] for row in feasible], dtype=float),
            only_non_dominated_front=True,
        )
        pareto = [feasible[int(index)] for index in front]
        pareto.sort(
            key=lambda row: (
                row["total_price"],
                -(row["performance_score"] or 0),
                row["relative_uncertainty_width"],
            )
        )
        recommendations = pareto[: int(settings["max_results"])]
        status = "COMPLETED"
    else:
        pareto, recommendations = [], []
        status = "NO_FEASIBLE_BUILDS"
    return {
        **base,
        "status": status,
        "algorithm": algorithm_name,
        "algorithm_evaluations": algorithm_evaluations,
        "evaluated_unique_builds": len(problem.cache),
        "compatible_builds_found": len(feasible),
        "pareto_builds_found": len(pareto),
        "recommendations": recommendations,
        "highlights": _highlights(recommendations),
        "diagnostics": _diagnostics(problem),
        "limitations": [
            "The Pareto front contains only configurations evaluated during this run; NSGA-II does not prove the global optimum.",
            "Prices are a cached offer snapshot and can change after collection.",
            "Performance and uncertainty are model estimates, not complete-system measurements.",
            "UNKNOWN compatibility evidence is excluded, so incomplete specifications can produce no feasible result.",
        ],
    }


class PoolOptimizationRunner:
    """Persist one optimizer run beside its immutable candidate snapshot."""

    def __init__(self, store):
        self.store = store

    def run(self, pool_id: str, settings: dict) -> None:
        status = self.store.read_optimization_status(pool_id)
        status.update(
            {"status": "OPTIMIZING", "started_at": datetime.now(UTC).isoformat()}
        )
        self.store.write_optimization_status(pool_id, status)
        try:
            result = optimize_pool(self.store.read_pool(pool_id), settings)
            self.store.write_optimization(pool_id, result)
            status.update(
                {
                    "status": result["status"],
                    "completed_at": datetime.now(UTC).isoformat(),
                    "algorithm": result.get("algorithm"),
                    "evaluated_unique_builds": result["evaluated_unique_builds"],
                    "compatible_builds_found": result["compatible_builds_found"],
                    "pareto_builds_found": result["pareto_builds_found"],
                    "result_available": True,
                }
            )
            self.store.write_optimization_status(pool_id, status)
            pool_status = self.store.read_status(pool_id)
            pool_status.update(
                {
                    "optimization_status": result["status"],
                    "recommendations_ready": result["status"] == "COMPLETED",
                    "compatible_builds_found": result["compatible_builds_found"],
                    "next_step": (
                        "Review the Pareto recommendations and verify current merchant prices."
                        if result["status"] == "COMPLETED"
                        else "Review optimizer diagnostics and add the missing specifications or candidates."
                    ),
                }
            )
            self.store.write_status(pool_id, pool_status)
        except (
            Exception
        ):  # Persist a safe failure; server logs keep implementation detail.
            status.update(
                {
                    "status": "FAILED",
                    "completed_at": datetime.now(UTC).isoformat(),
                    "result_available": False,
                    "message": "The optimizer could not complete this candidate snapshot.",
                }
            )
            self.store.write_optimization_status(pool_id, status)
            raise
