"""Build a reproducible whole-PC candidate snapshot before EA optimization."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path

from Implementation.src.api.serp_api import SearchError

CURRENCY_BY_COUNTRY = {"ca": "CAD", "us": "USD", "jp": "JPY"}
REQUIRED_COMPONENTS = (
    "CPU",
    "GPU",
    "Motherboard",
    "RAM",
    "SSD",
    "PSU",
    "Case",
    "Cooler",
)
PERFORMANCE_COMPONENTS = {"CPU", "GPU", "RAM", "SSD", "HDD"}
SEARCH_QUERIES = {
    "CPU": "desktop performance",
    "GPU": "desktop performance",
    "Motherboard": "desktop",
    "RAM": "desktop DDR5",
    "SSD": "NVMe",
    "PSU": "ATX",
    "Case": "ATX",
    "Cooler": "tower",
}

# These are broad discovery ranges, not fixed budget allocations. The EA still
# enforces the total build budget after compatible candidates are available.
BASE_PRICE_BANDS = {
    "CPU": ((0.04, 0.18), (0.18, 0.35)),
    "GPU": ((0.08, 0.30), (0.30, 0.60)),
    "Motherboard": ((0.03, 0.10), (0.10, 0.20)),
    "RAM": ((0.015, 0.06), (0.06, 0.12)),
    "SSD": ((0.015, 0.06), (0.06, 0.12)),
    "PSU": ((0.02, 0.07), (0.07, 0.13)),
    "Case": ((0.02, 0.07), (0.07, 0.13)),
    "Cooler": ((0.005, 0.035), (0.035, 0.08)),
}


def _bands(profile: str) -> dict[str, tuple[tuple[float, float], ...]]:
    bands = dict(BASE_PRICE_BANDS)
    if profile == "gpu_render":
        bands["GPU"] = ((0.10, 0.40), (0.40, 0.70))
        bands["CPU"] = ((0.04, 0.15), (0.15, 0.30))
    elif profile in ("cpu_compute", "cpu_render"):
        bands["CPU"] = ((0.06, 0.22), (0.22, 0.45))
        bands["GPU"] = ((0.06, 0.20), (0.20, 0.40))
    return bands


def create_search_plan(request: dict) -> dict:
    """Create exactly two price-band searches for each required component."""
    normalized = {
        "budget": float(request["budget"]),
        "country": request.get("country") or "ca",
        "location": request.get("location") or None,
        "currency": CURRENCY_BY_COUNTRY[request.get("country") or "ca"],
        "profile": request.get("profile") or "balanced_compute",
        "condition": request.get("condition") or "new",
        "minimums": {
            "ram_gb": float(request.get("minimums", {}).get("ram_gb", 16)),
            "vram_gb": float(request.get("minimums", {}).get("vram_gb", 0)),
            "storage_gb": float(request.get("minimums", {}).get("storage_gb", 500)),
        },
    }
    searches = []
    for component in REQUIRED_COMPONENTS:
        for band_number, (lower, upper) in enumerate(
            _bands(normalized["profile"])[component], start=1
        ):
            minimum_price = math.ceil(max(1.0, normalized["budget"] * lower))
            maximum_price = max(minimum_price, math.floor(normalized["budget"] * upper))
            condition = (
                f" {normalized['condition']}"
                if normalized["condition"] != "any"
                else ""
            )
            searches.append(
                {
                    "component": component,
                    "band": band_number,
                    "query": f"{SEARCH_QUERIES[component]}{condition}",
                    "min_price": minimum_price,
                    "max_price": maximum_price,
                    "limit": 20,
                }
            )
    return {
        "request": normalized,
        "required_components": list(REQUIRED_COMPONENTS),
        "searches": searches,
        "estimated_max_serpapi_calls": len(searches),
        "product_detail_calls": 0,
        "call_explanation": (
            "8 required component categories × 2 price bands. A fresh search "
            "uses one SerpAPI call; a valid local cache hit uses no new call."
        ),
        "scope_note": (
            "This stage collects offers and matches existing local specifications. "
            "Motherboard, PSU, case, and cooler compatibility enrichment is still "
            "required before the pool can be optimized by the EA."
        ),
    }


def _normalized_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


class CandidatePoolStore:
    def __init__(self, root: Path):
        self.root = root

    @staticmethod
    def _validate(pool_id: str) -> str:
        if not re.fullmatch(r"pool_[0-9]{8}_[0-9a-f]{16}", pool_id):
            raise ValueError("Invalid candidate-pool ID")
        return pool_id

    def directory(self, pool_id: str) -> Path:
        return self.root / self._validate(pool_id)

    @staticmethod
    def _write(path: Path, value: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
        )
        temporary.replace(path)

    def create(self, plan: dict) -> dict:
        stamp = datetime.now(UTC).strftime("%Y%m%d")
        pool_id = f"pool_{stamp}_{secrets.token_hex(8)}"
        directory = self.directory(pool_id)
        directory.mkdir(parents=True, exist_ok=False)
        self._write(directory / "plan.json", plan)
        status = {
            "pool_id": pool_id,
            "status": "QUEUED",
            "created_at": datetime.now(UTC).isoformat(),
            "progress": {
                "completed_searches": 0,
                "total_searches": len(plan["searches"]),
            },
            "api_calls": {
                "estimated_max_serpapi_calls": len(plan["searches"]),
                "completed_search_requests": 0,
                "cache_hits": 0,
                "provider_request_attempts": 0,
                "new_serpapi_calls": 0,
                "successful_new_calls": 0,
                "failed_provider_calls": 0,
                "product_detail_calls": 0,
            },
            "candidate_counts": {},
            "errors": [],
            "ready_for_ea": False,
        }
        self._write(directory / "status.json", status)
        return status

    def read_status(self, pool_id: str) -> dict:
        path = self.directory(pool_id) / "status.json"
        if not path.is_file():
            raise FileNotFoundError(pool_id)
        return json.loads(path.read_text())

    def write_status(self, pool_id: str, status: dict) -> None:
        self._write(self.directory(pool_id) / "status.json", status)

    def write_pool(self, pool_id: str, value: dict) -> None:
        self._write(self.directory(pool_id) / "pool.json", value)


class CandidatePoolBuilder:
    def __init__(self, search, catalog, predictor, store: CandidatePoolStore):
        self.search = search
        self.catalog = catalog
        self.predictor = predictor
        self.store = store

    def _conditions(self) -> dict:
        if self.predictor is None:
            return {}
        conditions = {}
        for metric, model in self.predictor.models.items():
            names = model["references"]["conditions"]
            row = model["references"]["rows"][0]
            conditions[metric] = {name: row[name] for name in names}
        return conditions

    def _prediction(self, component: str, features: dict) -> dict:
        if self.predictor is None or component not in PERFORMANCE_COMPONENTS:
            return {}
        try:
            result = self.predictor.evaluate(
                {
                    "features": {component: features},
                    "conditions": self._conditions(),
                    "available": {"ram_gb": 0, "vram_gb": 0, "storage_gb": 0},
                    "required": {"ram_gb": 0, "vram_gb": 0, "storage_gb": 0},
                    "compatibility": {
                        "socket": True,
                        "memory": True,
                        "pcie": True,
                        "case_fit": True,
                        "psu": True,
                        "cooling": True,
                    },
                },
                "balanced_compute",
            )
            return {
                "component_predictions": result["component_predictions"],
                "metric_scores": result["metric_scores"],
                "component_scores": result["component_scores"],
                "warnings": result["warnings"],
                "model_release": result["model_release"],
            }
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return {"error": str(exc)}

    @staticmethod
    def _condition_allowed(requested: str, item: dict) -> bool:
        if requested == "any":
            return True
        actual = str(item.get("condition") or "").casefold()
        if requested == "new":
            return not any(word in actual for word in ("used", "refurb", "renewed"))
        return requested in actual or not actual or actual == "not specified"

    @staticmethod
    def _minimum_status(component: str, features: dict, minimums: dict) -> str:
        capacity_fields = {
            "GPU": ("vram_gb", "vram_gb"),
            "RAM": ("capacity_gb", "ram_gb"),
            "SSD": ("capacity_reported", "storage_gb"),
        }
        if component not in capacity_fields:
            return "NOT_APPLICABLE"
        field, requirement = capacity_fields[component]
        minimum = minimums[requirement]
        if minimum <= 0:
            return "NOT_REQUIRED"
        value = features.get(field)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return "UNVERIFIED"
        return "MINIMUM_MET" if value >= minimum else "BELOW_MINIMUM"

    def build(self, pool_id: str, plan: dict) -> None:
        status = self.store.read_status(pool_id)
        status["status"] = "COLLECTING"
        self.store.write_status(pool_id, status)
        candidates: dict[tuple[str, str], dict] = {}
        errors = []
        requested_condition = plan["request"]["condition"]

        for index, item_plan in enumerate(plan["searches"], start=1):
            try:
                response = self.search.search(
                    item_plan["query"],
                    item_plan["component"],
                    plan["request"]["country"],
                    item_plan["limit"],
                    location=plan["request"]["location"],
                    min_price=item_plan["min_price"],
                    max_price=item_plan["max_price"],
                    sort_by=1,
                )
                status["api_calls"]["cache_hits"] += int(response["cached"])
                if not response["cached"]:
                    status["api_calls"]["provider_request_attempts"] += 1
                    status["api_calls"]["new_serpapi_calls"] += 1
                    status["api_calls"]["successful_new_calls"] += 1
                for listing in response["results"]:
                    price = listing.get("price")
                    if (
                        price is None
                        or price < item_plan["min_price"]
                        or price > item_plan["max_price"]
                        or not self._condition_allowed(requested_condition, listing)
                    ):
                        continue
                    component = item_plan["component"]
                    match = (
                        self.catalog.match(component, listing["title"])
                        if self.catalog is not None
                        and component in PERFORMANCE_COMPONENTS
                        else {
                            "status": "COMPATIBILITY_DATA_REQUIRED",
                            "candidate": None,
                        }
                    )
                    matched = match.get("candidate")
                    features = matched["features"] if matched else {}
                    minimum_status = self._minimum_status(
                        component, features, plan["request"]["minimums"]
                    )
                    if minimum_status == "BELOW_MINIMUM":
                        continue
                    identity = (
                        matched["id"]
                        if matched
                        else hashlib.sha256(
                            f"{component}:{_normalized_title(listing['title'])}".encode()
                        ).hexdigest()[:20]
                    )
                    key = (component, identity)
                    record = candidates.setdefault(
                        key,
                        {
                            "id": identity,
                            "component": component,
                            "name": matched["name"] if matched else listing["title"],
                            "features": features,
                            "specification_status": match["status"],
                            "minimum_requirement_status": minimum_status,
                            "predictions": {},
                            "offers": [],
                        },
                    )
                    offer_key = (
                        listing.get("product_id"),
                        listing.get("merchant"),
                        listing.get("url"),
                    )
                    if offer_key not in {
                        (o.get("product_id"), o.get("merchant"), o.get("url"))
                        for o in record["offers"]
                    }:
                        record["offers"].append(listing)
            except SearchError as exc:
                if exc.provider_attempted:
                    status["api_calls"]["provider_request_attempts"] += 1
                    status["api_calls"]["new_serpapi_calls"] += 1
                    status["api_calls"]["failed_provider_calls"] += 1
                errors.append(
                    {
                        "component": item_plan["component"],
                        "band": item_plan["band"],
                        "code": exc.code,
                        "message": str(exc),
                    }
                )
            status["progress"] = {
                "completed_searches": index,
                "total_searches": len(plan["searches"]),
            }
            status["api_calls"]["completed_search_requests"] = index
            status["errors"] = errors
            self.store.write_status(pool_id, status)

        for candidate in candidates.values():
            if candidate["features"]:
                candidate["predictions"] = self._prediction(
                    candidate["component"], candidate["features"]
                )
            candidate["offers"].sort(
                key=lambda offer: (
                    offer.get("price") is None,
                    offer.get("price") or float("inf"),
                )
            )

        records = sorted(
            candidates.values(), key=lambda row: (row["component"], row["name"])
        )
        counts = {
            component: sum(row["component"] == component for row in records)
            for component in REQUIRED_COMPONENTS
        }
        missing_compatibility = [
            component
            for component in ("Motherboard", "PSU", "Case", "Cooler")
            if counts[component]
        ]
        self.store.write_pool(
            pool_id,
            {
                "pool_id": pool_id,
                "request": plan["request"],
                "created_at": status["created_at"],
                "completed_at": datetime.now(UTC).isoformat(),
                "candidates": records,
                "candidate_counts": counts,
                "ready_for_ea": False,
                "blocking_requirements": [
                    "Normalize motherboard, PSU, case, and cooler compatibility fields.",
                    "Remove candidates without required specifications.",
                    "Implement the EA optimizer against this versioned snapshot.",
                ],
            },
        )
        status.update(
            {
                "status": "PARTIAL" if errors else "COLLECTED",
                "completed_at": datetime.now(UTC).isoformat(),
                "candidate_counts": counts,
                "candidate_total": len(records),
                "compatibility_enrichment_required": missing_compatibility,
                "ready_for_ea": False,
                "next_step": (
                    "Compatibility enrichment and the EA optimizer are required "
                    "before complete builds can be recommended."
                ),
            }
        )
        self.store.write_status(pool_id, status)
