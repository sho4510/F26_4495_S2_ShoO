"""Generate, verify, and optimize whole-PC combinations with NSGA-II.

Every evaluated chromosome selects exactly one candidate from each required
component category. The deterministic compatibility validator remains the sole
authority: exploratory candidates may be UNVERIFIED but never COMPATIBLE.
"""

from __future__ import annotations

import hashlib
import copy
import itertools
import json
import math
import re
import time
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
    validate_candidate,
    validate_build,
)
from Implementation.src.scorer.component_scoring import PROFILES, aggregate, relative_score, score_build
from Implementation.src.catalog.specification_store import sanitize_specifications
from Implementation.src.candidates.job_control import (
    JobCancelled,
    JobControl,
    JobDeadlineExceeded,
)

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


def _recent_verified_offer(offer: dict) -> bool:
    source = offer.get("price_source")
    if source not in {
        "identity_verified_product_page",
        "identity_verified_structured_product",
    }:
        return False
    if source == "identity_verified_structured_product" and offer.get("identity_verified") is not True:
        return False
    observed = _offer_observation_time(offer)
    return observed is not None and 0 <= datetime.now(UTC).timestamp() - observed <= 24 * 60 * 60


def _offer_quality(offer: dict, requested_condition: str) -> tuple[int, int]:
    """Keep verified unknown stock/condition from displacing confirmed offers."""
    condition = str(offer.get("condition") or "").strip().casefold()
    requested = str(requested_condition or "any").strip().casefold()
    known_condition = int(
        requested in {"new", "refurbished"} and condition == requested
    )
    return (
        int(str(offer.get("availability") or "").casefold() == "in_stock"),
        known_condition,
    )


def _same_exact_sku(left: dict, right: dict) -> bool:
    def normalized(value: object) -> str:
        return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())
    if any(left.get(field) and right.get(field) and normalized(left[field]) != normalized(right[field])
           for field in ("brand", "mpn")):
        return False
    def gtin(ids: dict) -> str | None:
        value = str(ids.get("gtin") or "")
        return value.zfill(14) if value.isdigit() and len(value) in {8, 12, 13, 14} else None

    left_gtin, right_gtin = gtin(left), gtin(right)
    if left_gtin and right_gtin:
        return left_gtin == right_gtin
    def key(ids: dict, name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(ids.get(name) or "").casefold())
    if not key(left, "brand") or key(left, "brand") != key(right, "brand"):
        return False
    left_mpn, right_mpn = key(left, "mpn"), key(right, "mpn")
    if left_mpn and right_mpn:
        return left_mpn == right_mpn
    # Some retailers label the manufacturer part number as the model number.
    # Require an explicit MPN on at least one side; generic family names alone
    # must never merge different board variants.
    return bool(
        left_mpn and left_mpn in {key(right, "model"), key(right, "model_number")}
        or right_mpn and right_mpn in {key(left, "model"), key(left, "model_number")}
    )


def _superseded_offer(candidate: dict, verified: list[dict], condition: str) -> bool:
    offer = candidate["selected_offer"]
    if _recent_verified_offer(offer):
        return False
    quality = _offer_quality(offer, condition)
    return any(
        _same_exact_sku(candidate.get("identifiers", {}), other.get("identifiers", {}))
        and all(
            actual >= expected for actual, expected in zip(
                _offer_quality(other["selected_offer"], condition), quality
            )
        )
        for other in verified
    )


def _offer(candidate: dict, currency: str, requested_condition: str = "any",
           *, allow_unverified_currency: bool = False) -> dict | None:
    latest = {}
    for index, offer in enumerate(candidate.get("offers", [])):
        condition = str(offer.get("condition") or "").strip().casefold()
        requested = str(requested_condition or "any").strip().casefold()
        if (
            _number(offer.get("price")) is None
            or _number(offer.get("price")) == 0
            or offer.get("currency") != currency
            or (not allow_unverified_currency
                and offer.get("currency_source") in {"market_inferred_unverified", "market_inferred"})
            or requested in {"new", "refurbished"}
            and condition in {"new", "refurbished", "used"}
            and condition != requested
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
    # An independently checked current product price takes precedence over a
    # cheaper search lead. Preserve offers with better stock/condition evidence.
    baseline = min(offers, key=lambda item: float(item["price"]))
    baseline_quality = _offer_quality(baseline, requested_condition)
    verified = [
        item for item in offers
        if _recent_verified_offer(item)
        and all(actual >= expected for actual, expected in zip(
            _offer_quality(item, requested_condition), baseline_quality
        ))
    ]
    if verified:
        offers = verified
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

CORE_CANDIDATE_FIELDS = {
    "CPU": ("model", "socket"),
    "Motherboard": ("socket", "memory_types"),
    "RAM": ("memory_type",),
    "PSU": ("wattage",),
    "Case": ("motherboard_form_factors",),
    "Cooler": ("supported_sockets",),
}

def _compatibility_policy(pool: dict, policy: str | None = None) -> str:
    resolved = policy or pool.get("request", {}).get("compatibility_policy") or "exploratory"
    if resolved not in {"strict", "exploratory"}:
        raise ValueError("compatibility_policy must be strict or exploratory")
    return resolved

def _missing_core_evidence(component: str, features: dict) -> list[str]:
    return [name for name in CORE_CANDIDATE_FIELDS.get(component, ()) if not features.get(name)]


def _clean_candidate(candidate: dict, offer: dict | None) -> dict:
    """Discard poisoned or unbound board-specific facts, never infer replacements."""
    result = dict(candidate)
    component = result.get("component")
    original_evidence = result.get("compatibility_evidence", {})
    features, evidence, issues = sanitize_specifications(
        component, result.get("features"), original_evidence, result.get("identifiers"))
    issues = [copy.deepcopy(issue) for issue in result.get("sanitization_issues", [])
              if isinstance(issue, dict) and not issue.get("resolved")] + issues
    if component == "GPU":
        width = _number(features.get("slots"))
        if width is not None and width > 8:
            features.pop("slots", None)
            evidence.pop("slots", None)
            issues.append({"field": "slots", "code": "GPU_SLOT_WIDTH_IMPLAUSIBLE",
                           "message": "A GPU wider than eight slots requires independent physical-width evidence."})
        ids = result.get("identifiers", {})
        offer = offer or {}
        offer_ids = offer.get("identifiers") if isinstance(offer.get("identifiers"), dict) else offer
        normalized = lambda value: re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())
        title = normalized(offer.get("title"))
        brand, mpn = normalized(ids.get("brand")), normalized(ids.get("mpn"))
        verified = bool(offer.get("identity_verified") is True and _same_exact_sku(ids, offer_ids))
        if not verified and not (brand and mpn and brand in title and mpn in title):
            for field in ("length_mm", "height_mm", "slots", "required_power_connectors", "recommended_psu_w", "board_power_w"):
                if field in features:
                    features.pop(field)
                    evidence.pop(field, None)
                    issues.append({"field": field, "code": "GPU_BOARD_IDENTITY_UNVERIFIED",
                                   "message": "The offer does not independently identify the exact GPU board; verify its physical specification."})
            issues.append({"field": "exact_board_identity", "code": "GPU_BOARD_IDENTITY_UNVERIFIED",
                           "message": "Match the seller offer to a specific GPU board before using model-specific specifications."})
    unique_issues = []
    seen_issues = set()
    for issue in issues:
        issue_key = (issue.get("field"), issue.get("code"))
        if issue_key in seen_issues:
            continue
        seen_issues.add(issue_key)
        original = original_evidence.get(issue.get("field"), {}) if isinstance(original_evidence, dict) else {}
        if isinstance(original, dict) and original.get("source_url"):
            issue["source_url"] = original["source_url"]
        unique_issues.append(issue)
    result["features"], result["compatibility_evidence"] = features, evidence
    result["specification_issues"] = unique_issues
    return result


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


def _align_cpu_predictions(rows: list[dict]) -> None:
    """Reuse a sourced exact-model CPU reference only when other inputs match.

    Identical CPU models must not receive different scores merely because one
    saved listing omitted TDP. Preserve the originating evidence and do not
    transfer data across model variants or conflicting inputs.
    """
    groups = {}
    for row in rows:
        model = str(row.get("features", {}).get("model") or "").casefold().strip()
        if model:
            groups.setdefault(model, []).append(row)
    for model_rows in groups.values():
        references = [row for row in model_rows
                      if row.get("specification_status") == "SOURCE_CONFIRMED"
                      and row.get("features", {}).get("tdp_w")
                      and row.get("compatibility_evidence", {}).get("tdp_w", {}).get("source_url")]
        for row in model_rows:
            if row.get("features", {}).get("tdp_w"):
                continue
            original = row.get("features", {})
            matches = [ref for ref in references
                       if {k: v for k, v in ref.get("features", {}).items() if k != "tdp_w"} == original]
            if len(matches) != 1:
                continue
            ref = matches[0]
            target_predictions = row.get("predictions", {}).get("component_predictions", {})
            ref_predictions = ref.get("predictions", {}).get("component_predictions", {})
            if set(target_predictions) != set(ref_predictions) or any(
                target_predictions[metric].get(key) != ref_predictions[metric].get(key)
                for metric in target_predictions
                for key in ("reference_id", "context_signature", "reference_context_signature")
            ):
                continue
            row["features"] = {**original, "tdp_w": ref["features"]["tdp_w"]}
            row["compatibility_evidence"] = {**row.get("compatibility_evidence", {}),
                                               "tdp_w": copy.deepcopy(ref["compatibility_evidence"]["tdp_w"])}
            row["predictions"] = copy.deepcopy(ref.get("predictions", {}))
            row["prediction_consistency_note"] = "CPU prediction uses sourced TDP and scores from an exact-model reference with matching inputs."
        for metric in ("cpu_single", "cpu_multi", "cpu_render"):
            values = [(_number(row.get("predictions", {}).get("component_predictions", {}).get(metric, {}).get("value")), row)
                      for row in model_rows]
            numeric = [value for value, _ in values if value is not None]
            if len(numeric) > 1 and max(numeric) - min(numeric) > 1e-6:
                for _value, row in values:
                    row.setdefault("prediction_consistency_warnings", []).append(
                        f"Different {metric} predictions exist for this CPU model; compare model inputs and source evidence.")


def candidate_readiness_report(pool: dict) -> dict:
    """Explain policy-specific and fully documented candidate availability."""

    currency = pool["request"]["currency"]
    profile = pool["request"]["profile"]
    condition = pool["request"].get("condition", "any")
    policy = _compatibility_policy(pool)
    collected = Counter()
    eligible = Counter()
    strictly_eligible = Counter()
    conditional_eligible = Counter()
    missing = {component: Counter() for component in REQUIRED_PARTS}
    missing_details = {component: Counter() for component in REQUIRED_PARTS}

    for candidate in pool.get("candidates", []):
        component = candidate.get("component")
        selected_offer = _offer(candidate, currency, condition,
                                allow_unverified_currency=policy == "exploratory")
        candidate = _clean_candidate(candidate, selected_offer)
        features = candidate.get("features")
        if component not in missing or not isinstance(features, dict):
            continue
        collected[component] += 1
        detail_reasons = _missing_required_evidence(component, features)
        core_reasons = _missing_core_evidence(component, features)
        shared_reasons = _missing_required_predictions(component, candidate, profile)
        if selected_offer is None:
            if any(
                offer.get("currency_source") in {"market_inferred_unverified", "market_inferred"}
                for offer in candidate.get("offers", [])
            ):
                shared_reasons.append("price:currency_unverified")
            else:
                shared_reasons.append("priced_offer")
        # Exploratory mode keeps unknown socket/clearance/connector fields as
        # conditional candidates.  Known incompatibilities are still rejected
        # later by the validator, and the UI marks these builds for review.
        reasons = list(detail_reasons if policy == "strict" else []) + shared_reasons
        if not shared_reasons and (policy == "exploratory" or not core_reasons):
            if detail_reasons:
                conditional_eligible[component] += 1
                missing_details[component].update(dict.fromkeys(detail_reasons, 1))
            else:
                strictly_eligible[component] += 1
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
            "fully_documented_eligible": strictly_eligible[component],
            "conditional_eligible": conditional_eligible[component],
            "most_common_missing_requirements": [
                {"field": field, "count": count}
                for field, count in missing[component].most_common(8)
            ],
            "most_common_missing_detail": [
                {"field": field, "count": count}
                for field, count in missing_details[component].most_common(8)
            ],
        }
    missing_components = [
        component for component in REQUIRED_PARTS if eligible[component] == 0
    ]
    return {
        "ready": not missing_components,
        "profile": profile,
        "compatibility_policy": policy,
        "missing_components": missing_components,
        "components": components,
    }


def prepare_candidates(
    pool: dict, policy: str | None = None,
) -> tuple[dict[str, list[dict]], list[str], dict[str, int]]:
    """Filter candidates according to the requested compatibility policy."""

    currency = pool["request"]["currency"]
    profile = pool["request"]["profile"]
    condition = pool["request"].get("condition", "any")
    policy = _compatibility_policy(pool, policy)
    grouped = {component: [] for component in REQUIRED_PARTS}
    excluded = Counter()
    for candidate in pool.get("candidates", []):
        component = candidate.get("component")
        selected_offer = _offer(candidate, currency, condition,
                                allow_unverified_currency=policy == "exploratory")
        candidate = _clean_candidate(candidate, selected_offer)
        if component not in grouped or not isinstance(candidate.get("features"), dict):
            continue
        # Reject only explicit title/specification contradictions.  A title is
        # never positive compatibility evidence, but a DDR5 title paired with
        # a parsed DDR4 field (or NVMe title paired with SATA) is unsafe data
        # and must not be allowed to form a plausible-looking build.
        candidate_quality = validate_candidate(candidate)
        candidate["candidate_quality"] = candidate_quality
        if candidate_quality["status"] != "COMPATIBLE":
            excluded[component] += 1
            continue
        # In exploratory mode missing compatibility evidence is represented as
        # UNKNOWN by validate_build instead of removing the listing before the
        # build search. Strict mode remains fully documented only.
        missing_evidence = (_missing_required_evidence(component, candidate["features"])
                            if policy == "strict" else [])
        if missing_evidence:
            excluded[component] += 1
            continue
        if not _has_required_predictions(component, candidate, profile):
            excluded[component] += 1
            continue
        if selected_offer is None:
            continue
        grouped[component].append(
            {
                **candidate,
                "selected_offer": selected_offer,
                "selected_price": float(selected_offer["price"]),
            }
        )
    _align_cpu_predictions(grouped["CPU"])
    for component, rows in grouped.items():
        verified = [row for row in rows if _recent_verified_offer(row["selected_offer"])]
        retained = [row for row in rows if not _superseded_offer(row, verified, condition)]
        excluded[component] += len(rows) - len(retained)
        grouped[component] = rows = retained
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
        "price_source": offer.get("price_source"),
        "price_confirmation": offer.get("price_confirmation"),
        "current_price_verified": _recent_verified_offer(offer),
        "availability": offer.get("availability", "unknown"),
        "condition": offer.get("condition") or "unknown",
        "candidate_source": offer.get("candidate_source") or "search_provider",
        "identifiers": candidate.get("identifiers", {}),
        "features": candidate["features"],
        "specification_status": candidate.get("specification_status"),
        "specification_issues": candidate.get("specification_issues", []),
        "prediction_consistency_note": candidate.get("prediction_consistency_note"),
        "prediction_consistency_warnings": candidate.get("prediction_consistency_warnings", []),
    }


class WholePCProblem(ElementwiseProblem):
    """Categorical whole-PC search problem evaluated through shared project code."""

    def __init__(self, candidates: dict[str, list[dict]], pool: dict, control=None, on_progress=None, compatibility_policy=None):
        self.components = list(REQUIRED_PARTS)
        self.candidates = candidates
        self.pool = pool
        self.budget = float(pool["request"]["budget"])
        self.currency = pool["request"]["currency"]
        self.profile = pool["request"]["profile"]
        self.compatibility_policy = _compatibility_policy(pool, compatibility_policy)
        self.required = dict(pool["request"]["minimums"])
        self.cache: dict[tuple[int, ...], dict] = {}
        self.control = control
        self.on_progress = on_progress
        super().__init__(
            n_var=len(self.components),
            n_obj=4,
            n_ieq_constr=4,
            xl=np.zeros(len(self.components), dtype=int),
            xu=np.array(
                [len(candidates[name]) - 1 for name in self.components], dtype=int
            ),
            vtype=int,
        )

    def evaluate_vector(self, vector: Any) -> dict:
        if self.control is not None:
            self.control.checkpoint("evaluating_builds")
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
            },
            "candidate_metadata": parts,
        }
        verification = validate_build(verifier_input, compatibility_policy=self.compatibility_policy)
        gpu_offer = parts["GPU"].get("selected_offer", {})
        gpu_title = str(gpu_offer.get("title") or "").casefold()
        gpu_identifiers = parts["GPU"].get("identifiers", {})
        gpu_brand = str(gpu_identifiers.get("brand") or "").casefold()
        gpu_mpn = str(gpu_identifiers.get("mpn") or "").casefold()
        independent_identifiers = gpu_offer.get("identifiers")
        if not isinstance(independent_identifiers, dict):
            independent_identifiers = gpu_offer
        verified_board_identity = (
            gpu_offer.get("identity_verified") is True
            and _same_exact_sku(gpu_identifiers, independent_identifiers)
        )
        if not verified_board_identity and (
            not gpu_title or not gpu_brand or gpu_brand not in gpu_title
            or gpu_mpn and gpu_mpn not in gpu_title
        ):
            verification["warnings"].append(
                "The GPU offer does not clearly identify the exact board variant; confirm the seller's model before relying on its dimensions or power connectors."
            )
        available = _availability(parts)
        unknown_clause_count = sum(
            clause.get("status") == "UNKNOWN"
            for check in verification.get("checks", {}).values()
            for clause in check.get("clauses", [])
        )
        compatibility_violation = float(len(verification["failures"]))
        if self.compatibility_policy == "strict":
            compatibility_violation += len(verification["missing_fields"])
        # Exploratory mode deliberately permits UNKNOWN compatibility checks so
        # online candidates can be compared. Any known failure remains a hard
        # constraint and the resulting card is labelled for manual review.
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
            float(unknown_clause_count),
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
            "unknown_compatibility_checks": unknown_clause_count,
            "verification_status": verification["status"],
            "verification": verification,
            "conditional": verification["status"] == "UNVERIFIED",
            "compatibility_policy": self.compatibility_policy,
            "requires_manual_review": True,
            "score_status": scored["status"],
            "missing_weighted_metrics": scored["missing_weighted_metrics"],
            "available": available,
            "required": self.required,
            "candidate_ids": {component: candidate["id"] for component, candidate in parts.items()},
        }
        if feasible:
            result["parts"] = {
                component: _public_part(candidate)
                for component, candidate in parts.items()
            }
            result["component_scores"] = scored["component_scores"]
            result["metric_scores"] = scored["metric_scores"]
        self.cache[key] = result
        if self.on_progress is not None:
            self.on_progress({"phase": "evaluating_builds", "evaluated_unique_builds": len(self.cache)})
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


def _budget_diagnostics(evaluated: list[dict], budget: float) -> dict:
    """Describe the cheapest evaluated build that fails only the budget gate.

    This is limited to the evaluated candidate set and saved offer prices; it
    does not prove a global minimum or establish current availability.
    """
    candidates = []
    for row in evaluated:
        constraints = row.get("constraints", {})
        if not isinstance(constraints, dict):
            continue
        required = ("budget", "compatibility", "capacity", "performance")
        if any(_number(constraints.get(key)) is None for key in required):
            continue
        if constraints["budget"] <= 1e-12:
            continue
        if any(constraints[key] > 1e-12 for key in required[1:]):
            continue
        price = _number(row.get("total_price"))
        if price is not None and price > budget:
            candidates.append(price)
    cheapest = min(candidates) if candidates else None
    return {
        "min_evaluated_feasible_price": cheapest,
        "budget_gap": round(cheapest - budget, 2) if cheapest is not None else None,
        "budget_diagnostic_scope": (
            "Cheapest evaluated build passing compatibility, capacity and performance "
            "checks; saved prices may be outdated. This is not a global minimum."
        ) if cheapest is not None else None,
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


def _build_signature(row: dict) -> str:
    """Identify a configuration independently of offer URLs and prices."""
    return json.dumps(
        [
            (component, re.sub(r"[^a-z0-9]+", "", str(part.get("name") or "").casefold()))
            for component, part in sorted(row["parts"].items())
        ],
        sort_keys=True,
        separators=(",", ":"),
    )


def _same_hardware(left: dict, right: dict, component: str) -> bool:
    """Compare aliases conservatively; no product-family inference is used."""
    normal = lambda value: re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())
    left_ids, right_ids = left.get("identifiers", {}), right.get("identifiers", {})
    for key in ("mpn", "gtin"):
        a, b = normal(left_ids.get(key)), normal(right_ids.get(key))
        if key == "gtin":
            a, b = a.zfill(14) if a else "", b.zfill(14) if b else ""
        if a and b and a != b:
            return False
    if _same_exact_sku(left_ids, right_ids):
        return True
    left_name, right_name = normal(left.get("name")), normal(right.get("name"))
    if component == "SSD":
        left_name = left_name.removeprefix("ssd").removesuffix("ssd")
        right_name = right_name.removeprefix("ssd").removesuffix("ssd")
    if left_name and left_name == right_name:
        return True
    if component == "CPU":
        left_model = normal(left.get("features", {}).get("model"))
        right_model = normal(right.get("features", {}).get("model"))
        if left_model and left_model == right_model:
            return True
    left_id, right_id = normal(left_ids.get("provider_product_id")), normal(right_ids.get("provider_product_id"))
    return bool(left_id and left_id == right_id)


def _same_build(left: dict, right: dict) -> bool:
    return all(_same_hardware(left["parts"][component], right["parts"][component], component)
               for component in REQUIRED_PARTS)


def _diversity(left: dict, right: dict) -> int:
    weights = {"CPU": 5, "GPU": 6, "Motherboard": 4}
    return sum(weights.get(component, 1) for component in REQUIRED_PARTS
               if not _same_hardware(left["parts"][component], right["parts"][component], component))


def _diverse_selection(rows: list[dict], anchors: list[dict], limit: int) -> list[dict]:
    remaining = []
    seen = {_build_signature(row) for row in anchors}
    for row in rows:
        signature = _build_signature(row)
        if signature in seen or any(_same_build(row, previous) for previous in anchors):
            continue
        seen.add(signature)
        remaining.append(row)
    chosen = []
    while remaining and len(chosen) < limit:
        references = anchors + chosen
        selected = max(remaining, key=lambda row: (
            min((_diversity(row, previous) for previous in references), default=0),
            row["verification_status"] == "COMPATIBLE",
            -(row.get("unknown_compatibility_checks") or 0),
            row.get("performance_score") or 0,
            -row["total_price"], row["build_id"],
        ))
        chosen.append(selected)
        remaining.remove(selected)
        remaining = [row for row in remaining if not _same_build(row, selected)]
    return chosen


def _other_feasible_builds(feasible: list[dict], front: list[dict], limit: int) -> list[dict]:
    """Return diverse evaluated alternatives, explicitly separate from Pareto."""
    front_ids = {row["build_id"] for row in front}
    return _diverse_selection([row for row in feasible if row["build_id"] not in front_ids], front, limit)


def _enrichment_targets(problem: WholePCProblem, displayed: list[dict], limit: int = 4) -> list[dict]:
    """Suggest bounded, promising unknown-evidence builds, never known failures."""
    displayed_ids = {row["build_id"] for row in displayed}
    possible = [row for row in problem.cache.values()
                if not row["verification"].get("failures")
                and row["constraints"]["budget"] <= 0
                and row["constraints"]["capacity"] <= 0
                and row["constraints"]["performance"] <= 0]
    possible.sort(key=lambda row: (-(row.get("performance_score") or 0),
                                   row.get("unknown_compatibility_checks", 0), row["total_price"]))
    targets, seen = [], set()
    for row in possible:
        parts = {component: problem.candidates[component][index]
                 for component, index in zip(problem.components, row["vector"])}
        unresolved = {}
        for field in row["verification"].get("missing_fields", []):
            component, separator, name = field.partition(".")
            if separator and component in parts:
                unresolved.setdefault(component, set()).add(name)
        for component, candidate in parts.items():
            for issue in candidate.get("specification_issues", []):
                if isinstance(issue, dict) and issue.get("field"):
                    unresolved.setdefault(component, set()).add(str(issue["field"]))
        if not unresolved:
            continue
        signature = tuple(sorted((component, parts[component]["id"], tuple(sorted(fields)))
                                 for component, fields in unresolved.items()))
        if signature in seen:
            continue
        seen.add(signature)
        component_targets = []
        for component, fields in sorted(unresolved.items()):
            candidate = parts[component]
            evidence = candidate.get("compatibility_evidence", {})
            urls = {value.get("source_url") for value in evidence.values()
                    if isinstance(value, dict) and value.get("source_url")}
            urls.update(issue.get("source_url") for issue in candidate.get("specification_issues", [])
                        if isinstance(issue, dict) and issue.get("source_url"))
            url = candidate.get("selected_offer", {}).get("url")
            if url:
                urls.add(url)
            component_targets.append({
                "candidate_id": candidate["id"], "component": component,
                "candidate_name": candidate.get("name"), "fields": sorted(fields),
                "issues": candidate.get("specification_issues", []),
                "source_urls": sorted(urls)[:5],
            })
        targets.append({
            "build_id": row["build_id"], "selected": row["build_id"] in displayed_ids,
            "verification_status": row["verification_status"],
            "performance_score": row["performance_score"], "total_price": row["total_price"],
            "missing_fields": row["verification"].get("missing_fields", []),
            "components": component_targets,
        })
        if len(targets) >= limit:
            break
    return targets


def _predicted_component_score(candidate: dict, component: str, profile: str) -> float | None:
    """Use the existing workload weights and reference-normalized metrics."""
    prefix = "cpu_" if component == "CPU" else "gpu_"
    weights = {metric: weight for metric, weight in PROFILES[profile].items()
               if metric.startswith(prefix) and weight > 0}
    if not weights:
        return None
    measurements = candidate.get("predictions", {}).get("component_predictions", {})
    try:
        scores = {metric: relative_score(measurements[metric]) for metric in weights}
        total = sum(weights.values())
        return aggregate(scores, {metric: weight / total for metric, weight in weights.items()})
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _performance_candidate_coverage(pool: dict, grouped: dict, policy: str) -> dict:
    """Explain why expensive collected CPU/GPU listings may not enter search."""
    request = pool["request"]
    result = {}
    for component in ("CPU", "GPU"):
        rows = [row for row in pool.get("candidates", []) if row.get("component") == component]
        reasons_count = Counter()
        blocked = []
        offer_count = predicted_count = 0
        for row in rows:
            offer = _offer(row, request["currency"], request.get("condition", "any"))
            clean = _clean_candidate(row, offer)
            offer_count += int(offer is not None)
            predictions = _missing_required_predictions(component, clean, request["profile"])
            predicted_count += int(not predictions)
            fields = (_missing_required_evidence(component, clean["features"]) if policy == "strict"
                      else _missing_core_evidence(component, clean["features"]))
            reasons = list(fields) + predictions
            if offer is None:
                reasons.append("no_valid_offer_or_currency")
            elif offer["price"] > request["budget"]:
                reasons.append("component_over_total_budget")
            if not reasons:
                continue
            reasons_count.update(set(reasons))
            valid_raw = [item for item in row.get("offers", []) if _number(item.get("price")) is not None]
            raw = max(valid_raw, key=lambda item: item["price"], default={})
            blocked.append({"name": row.get("name"), "candidate_id": row.get("id"),
                            "observed_price": raw.get("price"), "currency": raw.get("currency"),
                            "currency_source": raw.get("currency_source"), "reasons": reasons,
                            "predicted_component_score": _predicted_component_score(clean, component, request["profile"])})
        blocked.sort(key=lambda row: -(row.get("observed_price") or 0))
        result[component] = {"collected": len(rows), "valid_offer": offer_count,
                             "required_predictions_available": predicted_count,
                             "eligible_for_search": len(grouped[component]),
                             "blocked_reason_counts": dict(reasons_count),
                             "highest_priced_blocked_examples": blocked[:5]}
    return result


def _blocked_component_targets(pool: dict, grouped: dict, policy: str,
                               displayed: list[dict], limit_per_component: int = 2) -> list[dict]:
    """Suggest high-value *blocked* parts for lookup, never add them to the EA."""
    request = pool["request"]
    targets = []
    for component in ("CPU", "GPU"):
        # Compare like-for-like part scores, never compare CPU and GPU scales.
        selected_ids = {build["parts"][component]["id"] for build in displayed}
        baseline_scores = [_predicted_component_score(row, component, request["profile"])
                           for row in grouped[component] if row["id"] in selected_ids]
        baseline_scores = [score for score in baseline_scores if score is not None]
        baseline = max(baseline_scores) if baseline_scores else None
        eligible_ids = {row["id"] for row in grouped[component]}
        blocked = []
        for row in pool.get("candidates", []):
            if row.get("component") != component or row.get("id") in eligible_ids:
                continue
            offer = _offer(row, request["currency"], request.get("condition", "any"))
            cleaned = _clean_candidate(row, offer)
            fields = (_missing_required_evidence(component, cleaned["features"]) if policy == "strict"
                      else _missing_core_evidence(component, cleaned["features"]))
            predictions = _missing_required_predictions(component, cleaned, request["profile"])
            score = _predicted_component_score(cleaned, component, request["profile"])
            reasons = list(fields) + predictions
            if offer is None:
                reasons.append("no_valid_offer_or_currency")
            elif offer["price"] > request["budget"]:
                continue
            if not reasons:
                continue
            if score is not None and baseline is not None and score <= baseline:
                continue
            for reason in predictions:
                if reason.startswith("model_input:"):
                    fields.append(reason.partition(":")[2])
                elif reason.startswith("prediction:"):
                    metric = reason.partition(":")[2]
                    measurement = cleaned.get("predictions", {}).get("component_predictions", {}).get(metric, {})
                    if measurement.get("status") == "NO_NUMERIC_HARDWARE_EVIDENCE":
                        numeric_fields = ("cores", "threads", "base_mhz", "boost_mhz", "tdp_w") if component == "CPU" else (
                            "fp32_tflops", "bandwidth_gbs", "vram_gb", "shaders", "gpu_clock_mhz", "tdp_w")
                        fields.extend(name for name in numeric_fields if cleaned["features"].get(name) is None)
            if offer is None:
                fields += ["price", "currency", "availability"]
            for issue in cleaned.get("specification_issues", []):
                if issue.get("field"):
                    fields.append(issue["field"])
            raw_prices = [_number(offer.get("price")) for offer in row.get("offers", [])]
            price = max((value for value in raw_prices if value is not None), default=0)
            # Product model is useful for duplicate suppression and is not a SKU claim.
            model = str(cleaned["features"].get("model") or row.get("name") or "").casefold()
            blocked.append({"candidate_id": row["id"], "component": component,
                            "candidate_name": row.get("name"), "fields": list(dict.fromkeys(fields)),
                            "reasons": list(dict.fromkeys(reasons)), "predicted_component_score": score,
                            "baseline_component_score": baseline, "ranking_price_hint": price,
                            "model_key": re.sub(r"[^a-z0-9]+", "", model)})
        blocked.sort(key=lambda row: (row["predicted_component_score"] is not None,
                                      row["predicted_component_score"] or 0,
                                      row["ranking_price_hint"]), reverse=True)
        seen_models = set()
        for row in blocked:
            if row["model_key"] in seen_models:
                continue
            seen_models.add(row["model_key"])
            row.pop("model_key")
            row.pop("ranking_price_hint")
            targets.append(row)
            if len(seen_models) >= limit_per_component:
                break
    return targets


def optimize_pool(pool: dict, settings: dict | None = None, *, control=None, on_progress=None) -> dict:
    """Run deterministic NSGA-II and return an auditable Pareto recommendation."""

    def checkpoint(phase: str) -> None:
        if control is not None:
            control.checkpoint(phase)
        if on_progress is not None:
            on_progress({"phase": phase})

    checkpoint("preparing_candidates")

    settings = {
        "population_size": 96,
        "generations": 60,
        "seed": 20261105,
        "max_results": 6,
        **(settings or {}),
    }
    policy = _compatibility_policy(pool, settings.get("compatibility_policy"))
    settings["compatibility_policy"] = policy
    candidates, missing_components, excluded_counts = prepare_candidates(pool, policy)
    counts = {name: len(rows) for name, rows in candidates.items()}
    total_space = math.prod(counts.values()) if not missing_components else 0
    base = {
        "optimizer_version": OPTIMIZER_VERSION,
        "pool_id": pool.get("pool_id"),
        "collection": dict(pool.get("collection") or {}),
        "request": {**pool["request"], "compatibility_policy": policy},
        "created_at": datetime.now(UTC).isoformat(),
        "profile": pool["request"]["profile"],
        "compatibility_policy": policy,
        "budget": pool["request"]["budget"],
        "currency": pool["request"]["currency"],
        "settings": settings,
        "objectives": [
            {"name": "total_price", "direction": "minimize"},
            {"name": "predicted_workload_score", "direction": "maximize"},
            {"name": "relative_90_interval_width", "direction": "minimize"},
            {"name": "unknown_compatibility_checks", "direction": "minimize"},
        ],
        "hard_constraints": [
            "total price <= budget",
            "validator status == COMPATIBLE" if policy == "strict" else "no known compatibility failure and all core evidence present",
            "minimum RAM/VRAM/storage capacities",
            "all workload-weighted performance metrics available",
        ],
        "candidate_counts": counts,
        "performance_candidate_coverage": _performance_candidate_coverage(pool, candidates, policy),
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
            "eligible_builds_found": 0,
            "verified_builds_found": 0,
            "conditional_builds_found": 0,
            "pareto_builds_found": 0,
            "recommendations": [],
            "alternatives": [],
            "highlights": {},
            "diagnostics": {},
            "enrichment_targets": [],
            "blocked_component_targets": _blocked_component_targets(pool, candidates, policy, []),
        }

    checkpoint("initializing_search")
    problem = WholePCProblem(candidates, pool, control=control, on_progress=on_progress, compatibility_policy=policy)
    population_size = min(int(settings["population_size"]), total_space)
    if total_space == 1:
        problem.evaluate_vector(np.zeros(len(REQUIRED_PARTS), dtype=int))
        algorithm_evaluations = 1
        algorithm_name = "EXACT_SINGLE_COMBINATION"
    else:
        sampling: object = IntegerRandomSampling()
        if total_space <= population_size:
            vectors = []
            for vector in itertools.product(*(range(counts[name]) for name in REQUIRED_PARTS)):
                checkpoint("preparing_initial_population")
                vectors.append(vector)
            sampling = np.asarray(vectors, dtype=int)
        algorithm = NSGA2(
            pop_size=max(2, population_size),
            sampling=sampling,
            crossover=SBX(prob=0.9, eta=15, repair=RoundingRepair()),
            mutation=PM(eta=20, repair=RoundingRepair()),
            eliminate_duplicates=True,
        )
        def generation_progress(algorithm) -> None:
            checkpoint("optimizing_generation")
            if on_progress is not None:
                on_progress({
                    "phase": "optimizing_generation",
                    "generation": int(algorithm.n_gen),
                    "evaluated_unique_builds": len(problem.cache),
                })

        result = minimize(
            problem,
            algorithm,
            ("n_gen", int(settings["generations"])),
            seed=int(settings["seed"]),
            verbose=False,
            callback=generation_progress,
        )
        algorithm_evaluations = int(result.algorithm.evaluator.n_eval)
        algorithm_name = "NSGA-II"

    checkpoint("ranking_results")
    feasible = [row for row in problem.cache.values() if row["feasible"]]
    if feasible:
        front = NonDominatedSorting().do(
            np.asarray([row["objectives"] for row in feasible], dtype=float),
            only_non_dominated_front=True,
        )
        pareto = [feasible[int(index)] for index in front]
        all_front = list(pareto)
        pareto.sort(
            key=lambda row: (
                row["total_price"],
                -(row["performance_score"] or 0),
                row["relative_uncertainty_width"],
            )
        )
        max_results = max(1, int(settings["max_results"]))
        # The budget is a ceiling; lead with the highest predicted score among
        # every feasible evaluated build. Unknown checks remain visible and are
        # still an independent Pareto objective.
        first = max(feasible, key=lambda row: (
            row["performance_score"],
            -(row.get("unknown_compatibility_checks") or 0),
            -row["relative_uncertainty_width"], -row["total_price"],
        ))
        all_front_ids = {row["build_id"] for row in all_front}
        other_rows = [row for row in feasible if row["build_id"] not in all_front_ids]
        # Reserve space for differentiated non-Pareto alternatives when present.
        reserve = min(2, max_results - 1) if other_rows else 0
        recommendations = [first] + _diverse_selection(pareto, [first], max_results - reserve - 1)
        alternatives = []
        # Preserve a distinct economical and/or value option separately from
        # the performance-first recommendations, within the same result cap.
        for candidate in (min(feasible, key=lambda row: row["total_price"]),
                          max(feasible, key=lambda row: (row["performance_score"] or 0) / row["total_price"])):
            if (len(recommendations) + len(alternatives) < max_results
                    and not any(_same_build(candidate, row) for row in recommendations + alternatives)):
                alternatives.append(candidate)
        alternatives += _diverse_selection(
            other_rows, recommendations + alternatives,
            max_results - len(recommendations) - len(alternatives),
        )
        # If the reserved slots could not be filled, return other distinct Pareto rows.
        recommendations += _diverse_selection(pareto, recommendations + alternatives,
                                               max_results - len(recommendations) - len(alternatives))
        recommendations.sort(key=lambda row: (-(row["performance_score"] or 0), row["unknown_compatibility_checks"], row["total_price"]))
        status = "COMPLETED"
    else:
        pareto, recommendations, alternatives = [], [], []
        status = "NO_FEASIBLE_BUILDS"
    diagnostics = _diagnostics(problem)
    if not feasible:
        diagnostics.update(
            _budget_diagnostics(list(problem.cache.values()), float(pool["request"]["budget"]))
        )
    checkpoint("finalizing_results")
    return {
        **base,
        "status": status,
        "algorithm": algorithm_name,
        "algorithm_evaluations": algorithm_evaluations,
        "evaluated_unique_builds": len(problem.cache),
        "eligible_builds_found": len(feasible),
        "verified_builds_found": sum(row["verification_status"] == "COMPATIBLE" for row in feasible),
        "conditional_builds_found": sum(row["verification_status"] == "UNVERIFIED" for row in feasible),
        "compatible_builds_found": sum(row["verification_status"] == "COMPATIBLE" for row in feasible),
        "pareto_builds_found": len(pareto),
        "recommendations": recommendations,
        "alternatives": alternatives,
        "highlights": _highlights(recommendations + alternatives),
        "diagnostics": diagnostics,
        "enrichment_targets": _enrichment_targets(problem, recommendations + alternatives),
        "blocked_component_targets": _blocked_component_targets(pool, candidates, policy, recommendations + alternatives),
        "limitations": [
            "The Pareto front contains only configurations evaluated during this run; NSGA-II does not prove the global optimum.",
            "Prices are a cached offer snapshot and can change after collection.",
            "Performance and uncertainty are model estimates, not complete-system measurements.",
            "Exploratory UNVERIFIED builds require manual confirmation; unknown compatibility is not a pass." if policy == "exploratory" else "UNKNOWN compatibility evidence is excluded in strict mode.",
        ],
    }


class PoolOptimizationRunner:
    """Persist one optimizer run beside its immutable candidate snapshot."""

    def __init__(self, store, *, deadline_seconds: float = 900):
        self.store = store
        self.deadline_seconds = deadline_seconds

    def run(self, pool_id: str, settings: dict, *, job_control=None) -> None:
        status = self.store.read_optimization_status(pool_id)
        try:
            previous_result = self.store.read_optimization(pool_id)
        except FileNotFoundError:
            previous_result = None
        previous_available = previous_result is not None
        control = job_control or JobControl(
            self.store, pool_id, stage="optimization", deadline_seconds=self.deadline_seconds
        )
        started_at = datetime.now(UTC).isoformat()
        status.update(
            {
                "status": "OPTIMIZING",
                "phase": "loading_snapshot",
                "started_at": started_at,
                "updated_at": started_at,
                "deadline_at": control.deadline_at,
                "retryable": False,
                "result_available": previous_available,
                "result_is_previous": previous_available,
            }
        )
        self.store.write_optimization_status(pool_id, status)
        last_progress_write = time.monotonic()

        def progress(details: dict) -> None:
            nonlocal last_progress_write
            old_phase = status.get("phase")
            status.update(details)
            now = time.monotonic()
            if old_phase != status.get("phase") or now - last_progress_write >= 1:
                status["updated_at"] = datetime.now(UTC).isoformat()
                self.store.write_optimization_status(pool_id, status)
                last_progress_write = now

        def stopped(terminal: str, message: str, reason: str) -> None:
            completed_at = datetime.now(UTC).isoformat()
            status.update({
                "status": terminal,
                "phase": "stopped",
                "completed_at": completed_at,
                "updated_at": completed_at,
                "result_available": previous_available,
                "result_is_previous": previous_available,
                "retryable": True,
                "stop_reason": reason,
                "error_code": {
                    "cancel_requested": "JOB_CANCELLED",
                    "deadline_exceeded": "JOB_DEADLINE_EXCEEDED",
                    "optimizer_failed": "OPTIMIZER_FAILED",
                }[reason],
                "message": message,
            })
            self.store.write_optimization_status(pool_id, status)
            pool_status = self.store.read_status(pool_id)
            pool_status.update({
                "optimization_status": terminal,
                "recommendations_ready": bool(previous_result and previous_result.get("recommendations")),
                "updated_at": completed_at,
                "next_step": message,
            })
            self.store.write_status(pool_id, pool_status)

        try:
            pool = self.store.read_pool(pool_id)
            status["request"] = dict(pool["request"])
            control.checkpoint("loading_snapshot")
            result = optimize_pool(pool, settings, control=control, on_progress=progress)
            control.checkpoint("saving_result")
            progress({"phase": "saving_result"})
            self.store.write_optimization(pool_id, result)
            completed_at = datetime.now(UTC).isoformat()
            status.update(
                {
                    "status": result["status"],
                    "phase": "completed",
                    "completed_at": completed_at,
                    "updated_at": completed_at,
                    "algorithm": result.get("algorithm"),
                    "evaluated_unique_builds": result["evaluated_unique_builds"],
                    "compatible_builds_found": result["compatible_builds_found"],
                    "eligible_builds_found": result["eligible_builds_found"],
                    "verified_builds_found": result["verified_builds_found"],
                    "conditional_builds_found": result["conditional_builds_found"],
                    "pareto_builds_found": result["pareto_builds_found"],
                    "result_available": True,
                    "result_is_previous": False,
                    "retryable": result["status"] != "COMPLETED",
                }
            )
            self.store.write_optimization_status(pool_id, status)
            pool_status = self.store.read_status(pool_id)
            pool_status.update(
                {
                    "optimization_status": result["status"],
                    "recommendations_ready": result["status"] == "COMPLETED",
                    "compatible_builds_found": result["compatible_builds_found"],
                    "eligible_builds_found": result["eligible_builds_found"],
                    "verified_builds_found": result["verified_builds_found"],
                    "conditional_builds_found": result["conditional_builds_found"],
                    "updated_at": completed_at,
                    "next_step": (
                        "Review the Pareto recommendations and verify current merchant prices."
                        if result["status"] == "COMPLETED"
                        else "Review optimizer diagnostics and add the missing specifications or candidates."
                    ),
                }
            )
            self.store.write_status(pool_id, pool_status)
        except JobCancelled:
            stopped(
                "CANCELLED", "Optimization was cancelled. You can start it again.", "cancel_requested"
            )
        except JobDeadlineExceeded:
            stopped(
                "INTERRUPTED",
                "Optimization reached its time limit. The previous result, if available, is unchanged; you can retry.",
                "deadline_exceeded",
            )
        except (
            Exception
        ):  # Persist a safe failure; server logs keep implementation detail.
            stopped(
                "FAILED", "The optimizer could not complete this candidate snapshot. You can retry.", "optimizer_failed"
            )
            raise
