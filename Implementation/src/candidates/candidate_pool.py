"""Build a reproducible whole-PC candidate snapshot before EA optimization."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path

from Implementation.src.api.serp_api import SearchError, safe_url
from Implementation.src.catalog.icecat_client import IcecatClient, IcecatError
from Implementation.src.catalog.specification_enrichment import (
    SpecificationEnricher,
    extract_identifiers,
)
from Implementation.src.catalog.specification_store import (
    SpecificationStore,
    has_exact_identity,
)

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
DETAIL_LIMIT_PER_COMPONENT = 3
ICECAT_LIMIT_PER_COMPONENT = 3
SEARCH_QUERIES = {
    "CPU": "desktop performance",
    "GPU": "desktop performance",
    "Motherboard": "desktop",
    "RAM": "desktop memory kit",
    "SSD": "NVMe",
    "PSU": "ATX",
    "Case": "ATX",
    "Cooler": "tower",
}
FALLBACK_QUERIES = {
    "CPU": "desktop processor",
    "GPU": "desktop graphics card",
    "Motherboard": "desktop motherboard",
    "RAM": "DDR5 memory kit",
    "SSD": "NVMe SSD",
    "PSU": "ATX power supply",
    "Case": "ATX PC case",
    "Cooler": "CPU air cooler",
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
    profile_bands = _bands(normalized["profile"])
    for component in REQUIRED_COMPONENTS:
        for band_number, (lower, upper) in enumerate(
            profile_bands[component], start=1
        ):
            # Search both currently common desktop-memory standards.  Splitting RAM
            # only by price previously produced a DDR5-only pool, which made every
            # otherwise valid AM4/DDR4 build impossible.  Each standard receives the
            # full RAM discovery range; the EA still enforces the total build budget.
            if component == "RAM":
                lower = profile_bands[component][0][0]
                upper = profile_bands[component][-1][1]
            minimum_price = math.ceil(max(1.0, normalized["budget"] * lower))
            maximum_price = max(minimum_price, math.floor(normalized["budget"] * upper))
            condition = (
                f" {normalized['condition']}"
                if normalized["condition"] != "any"
                else ""
            )
            query = SEARCH_QUERIES[component]
            if component == "RAM":
                capacity = normalized["minimums"]["ram_gb"]
                capacity_text = f"{capacity:g}GB" if capacity else ""
                query = (
                    f"desktop {'DDR4' if band_number == 1 else 'DDR5'} "
                    f"memory kit {capacity_text}"
                ).strip()
            elif component == "SSD":
                capacity = normalized["minimums"]["storage_gb"]
                capacity_text = (
                    f"{capacity:g}GB"
                    if band_number == 1 and capacity
                    else f"{max(1, math.ceil(capacity / 1000)):g}TB"
                    if capacity
                    else ""
                )
                query = f"NVMe SSD {capacity_text}".strip()
            elif component == "GPU" and normalized["minimums"]["vram_gb"]:
                query = (
                    f"{query} {normalized['minimums']['vram_gb']:g}GB VRAM"
                )
            searches.append(
                {
                    "component": component,
                    "band": band_number,
                    "query": f"{query}{condition}",
                    "min_price": minimum_price,
                    "max_price": maximum_price,
                    "limit": 20,
                }
            )
    return {
        "request": normalized,
        "required_components": list(REQUIRED_COMPONENTS),
        "searches": searches,
        "listing_search_calls": len(searches),
        "fallback_search_calls": len(REQUIRED_COMPONENTS),
        "product_detail_calls": len(REQUIRED_COMPONENTS) * DETAIL_LIMIT_PER_COMPONENT,
        "open_icecat_calls": len(REQUIRED_COMPONENTS) * ICECAT_LIMIT_PER_COMPONENT,
        "estimated_max_serpapi_calls": len(searches)
        + len(REQUIRED_COMPONENTS)
        + len(REQUIRED_COMPONENTS) * DETAIL_LIMIT_PER_COMPONENT,
        "call_explanation": (
            "8 categories × 2 listing searches, at most one broader fallback for "
            "each category that returned zero retained candidates, plus at most 3 "
            "deduplicated product-detail lookups per category. Valid cache hits use "
            "no new call."
        ),
        "specification_call_explanation": (
            "With Open Icecat credentials, at most 3 exact GTIN or brand-plus-MPN "
            "datasheet lookups are attempted per component. This cache and call "
            "budget are separate from SerpAPI."
        ),
        "scope_note": (
            "This stage collects offers and enriches explicit structured compatibility "
            "specifications. Missing fields remain UNKNOWN; combinations still need "
            "validator and EA processing."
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
                "estimated_max_serpapi_calls": plan["estimated_max_serpapi_calls"],
                "completed_search_requests": 0,
                "cache_hits": 0,
                "provider_request_attempts": 0,
                "new_serpapi_calls": 0,
                "successful_new_calls": 0,
                "failed_provider_calls": 0,
                "product_detail_calls": 0,
                "product_detail_requests": 0,
                "product_detail_cache_hits": 0,
                "product_detail_failures": 0,
                "fallback_search_requests": 0,
                "fallback_search_cache_hits": 0,
                "fallback_search_failures": 0,
                "local_specification_hits": 0,
                "local_specification_writes": 0,
                "open_icecat_requests": 0,
                "open_icecat_calls": 0,
                "open_icecat_cache_hits": 0,
                "open_icecat_matches": 0,
                "open_icecat_not_found": 0,
                "open_icecat_failures": 0,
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

    def read_pool(self, pool_id: str) -> dict:
        path = self.directory(pool_id) / "pool.json"
        if not path.is_file():
            raise FileNotFoundError(pool_id)
        return json.loads(path.read_text())

    def create_optimization(self, pool_id: str, settings: dict) -> dict:
        # Resolve the completed snapshot before creating a job record.
        self.read_pool(pool_id)
        status = {
            "pool_id": pool_id,
            "status": "QUEUED",
            "created_at": datetime.now(UTC).isoformat(),
            "settings": settings,
            "result_available": False,
        }
        self.write_optimization_status(pool_id, status)
        return status

    def read_optimization_status(self, pool_id: str) -> dict:
        path = self.directory(pool_id) / "optimization_status.json"
        if not path.is_file():
            raise FileNotFoundError(pool_id)
        return json.loads(path.read_text())

    def write_optimization_status(self, pool_id: str, value: dict) -> None:
        self._write(self.directory(pool_id) / "optimization_status.json", value)

    def read_optimization(self, pool_id: str) -> dict:
        path = self.directory(pool_id) / "optimization.json"
        if not path.is_file():
            raise FileNotFoundError(pool_id)
        return json.loads(path.read_text())

    def write_optimization(self, pool_id: str, value: dict) -> None:
        self._write(self.directory(pool_id) / "optimization.json", value)


class CandidatePoolBuilder:
    def __init__(
        self,
        search,
        catalog,
        predictor,
        store: CandidatePoolStore,
        enricher: SpecificationEnricher | None = None,
        specification_store: SpecificationStore | None = None,
        icecat: IcecatClient | None = None,
    ):
        self.search = search
        self.catalog = catalog
        self.predictor = predictor
        self.store = store
        self.enricher = enricher or SpecificationEnricher()
        self.specification_store = specification_store
        self.icecat = icecat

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
    def _model_features(
        component: str, features: dict, identifiers: dict | None
    ) -> dict:
        """Map compatibility names to the deployed model feature schema."""

        result = dict(features)
        identifiers = identifiers or {}
        brand = str(identifiers.get("brand") or "").strip().casefold()
        vendor = {
            "kingston technology": "kingston",
            "western digital": "wd",
            "teamgroup": "team",
        }.get(brand, brand)
        if vendor:
            result.setdefault("vendor", vendor)
        if component == "RAM":
            result.setdefault("generation", result.get("memory_type"))
        elif component in ("SSD", "HDD"):
            result.setdefault("capacity_reported", result.get("capacity_gb"))
            interface = str(result.get("interface") or "").casefold()
            if "nvme" in interface:
                result.setdefault("interface_hint", "NVMe")
            elif "sata" in interface:
                result.setdefault("interface_hint", "SATA")
            match = re.search(r"pcie\s*(?:gen\s*)?(\d+)", interface)
            if match:
                result.setdefault(
                    "explicit_pcie_generation", float(match.group(1))
                )
        return {key: value for key, value in result.items() if value is not None}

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
            "GPU": (("vram_gb",), "vram_gb"),
            "RAM": (("capacity_gb",), "ram_gb"),
            "SSD": (("capacity_gb", "capacity_reported"), "storage_gb"),
        }
        if component not in capacity_fields:
            return "NOT_APPLICABLE"
        fields, requirement = capacity_fields[component]
        minimum = minimums[requirement]
        if minimum <= 0:
            return "NOT_REQUIRED"
        value = next(
            (
                features.get(field)
                for field in fields
                if features.get(field) is not None
            ),
            None,
        )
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

        def retain_listing(item_plan: dict, listing: dict) -> None:
            price = listing.get("price")
            if (
                price is None
                or price < item_plan["min_price"]
                or price > item_plan["max_price"]
                or not self._condition_allowed(requested_condition, listing)
            ):
                return
            component = item_plan["component"]
            identifiers = extract_identifiers(listing)
            match = (
                self.catalog.match(component, listing["title"])
                if self.catalog is not None and component in PERFORMANCE_COMPONENTS
                else {
                    "status": "COMPATIBILITY_DATA_REQUIRED",
                    "candidate": None,
                }
            )
            matched = match.get("candidate")
            features = matched["features"] if matched else {}
            stored = (
                self.specification_store.lookup(component, identifiers)
                if self.specification_store is not None
                and has_exact_identity(identifiers)
                else None
            )
            if stored:
                status["api_calls"]["local_specification_hits"] += 1
                features = {**features, **stored["features"]}
            minimum_status = self._minimum_status(
                component, features, plan["request"]["minimums"]
            )
            if minimum_status == "BELOW_MINIMUM":
                return
            exact_identity = None
            if has_exact_identity(identifiers):
                exact_identity = (
                    identifiers.get("gtin")
                    or identifiers.get("provider_product_id")
                    or ":".join(
                        (
                            identifiers["brand"],
                            identifiers.get("mpn") or identifiers["model"],
                        )
                    )
                )
            identity = (
                hashlib.sha256(f"{component}:{exact_identity}".encode()).hexdigest()[:20]
                if exact_identity
                else matched["id"]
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
                    "identifiers": identifiers,
                    "local_specification_id": stored["spec_id"] if stored else None,
                    "specification_status": match["status"],
                    "reference_match_status": match["status"],
                    "compatibility_evidence": {},
                    "missing_compatibility_fields": [],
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
                (offer.get("product_id"), offer.get("merchant"), offer.get("url"))
                for offer in record["offers"]
            }:
                record["offers"].append(listing)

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
                    retain_listing(item_plan, listing)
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

        if plan.get("fallback_search_calls"):
            present = {component for component, _identity in candidates}
            for component in REQUIRED_COMPONENTS:
                if component in present:
                    continue
                component_plans = [
                    row for row in plan["searches"] if row["component"] == component
                ]
                fallback_plan = {
                    "component": component,
                    "band": "fallback",
                    "query": (
                        f"{FALLBACK_QUERIES[component]} {requested_condition}"
                        if requested_condition != "any"
                        else FALLBACK_QUERIES[component]
                    ),
                    "min_price": min(row["min_price"] for row in component_plans),
                    "max_price": max(row["max_price"] for row in component_plans),
                    "limit": 20,
                }
                status["api_calls"]["fallback_search_requests"] += 1
                try:
                    response = self.search.search(
                        fallback_plan["query"],
                        component,
                        plan["request"]["country"],
                        fallback_plan["limit"],
                        location=plan["request"]["location"],
                        min_price=fallback_plan["min_price"],
                        max_price=fallback_plan["max_price"],
                        sort_by=None,
                    )
                    if response["cached"]:
                        status["api_calls"]["cache_hits"] += 1
                        status["api_calls"]["fallback_search_cache_hits"] += 1
                    else:
                        status["api_calls"]["provider_request_attempts"] += 1
                        status["api_calls"]["new_serpapi_calls"] += 1
                        status["api_calls"]["successful_new_calls"] += 1
                    for listing in response["results"]:
                        retain_listing(fallback_plan, listing)
                except SearchError as exc:
                    status["api_calls"]["fallback_search_failures"] += 1
                    if exc.provider_attempted:
                        status["api_calls"]["provider_request_attempts"] += 1
                        status["api_calls"]["new_serpapi_calls"] += 1
                        status["api_calls"]["failed_provider_calls"] += 1
                    errors.append(
                        {
                            "component": component,
                            "stage": "fallback_search",
                            "code": exc.code,
                            "message": str(exc),
                        }
                    )
                status["errors"] = errors
                self.store.write_status(pool_id, status)

        detail_counts = {component: 0 for component in REQUIRED_COMPONENTS}
        icecat_counts = {component: 0 for component in REQUIRED_COMPONENTS}
        retained_candidates = []
        for candidate in candidates.values():
            candidate["offers"].sort(
                key=lambda offer: (
                    offer.get("price") is None,
                    offer.get("price") or float("inf"),
                )
            )
            component = candidate["component"]
            stored = (
                self.specification_store.lookup(
                    component, candidate.get("identifiers")
                )
                if self.specification_store is not None
                and has_exact_identity(candidate.get("identifiers"))
                else None
            )
            if stored:
                candidate["features"] = {
                    **candidate["features"],
                    **stored["features"],
                }
                candidate["local_specification_id"] = stored["spec_id"]
            initial_offer = candidate["offers"][0] if candidate["offers"] else {}
            initial = self.enricher.enrich(
                component,
                candidate["features"],
                {"description": initial_offer.get("title", "")},
                source_url=initial_offer.get("url"),
                known_model=candidate["name"]
                if candidate.get("reference_match_status") == "REVIEW_REFERENCE"
                else None,
            )
            enrichment = initial
            token_offer = next(
                (offer for offer in candidate["offers"] if offer.get("page_token")),
                None,
            )
            if (
                initial["missing_fields"]
                and token_offer is not None
                and detail_counts[component] < DETAIL_LIMIT_PER_COMPONENT
            ):
                detail_counts[component] += 1
                status["api_calls"]["product_detail_requests"] += 1
                try:
                    detail = self.search.product_details(
                        token_offer["page_token"], plan["request"]["country"]
                    )
                    if detail["cached"]:
                        status["api_calls"]["product_detail_cache_hits"] += 1
                    else:
                        status["api_calls"]["product_detail_calls"] += 1
                        status["api_calls"]["provider_request_attempts"] += 1
                        status["api_calls"]["new_serpapi_calls"] += 1
                        status["api_calls"]["successful_new_calls"] += 1
                    detail_identifiers = extract_identifiers(
                        token_offer, detail["details"]
                    )
                    product_results = detail["details"].get("product_results", {})
                    about = (
                        product_results.get("about_the_product", {})
                        if isinstance(product_results, dict)
                        else {}
                    )
                    detail_source_url = (
                        safe_url(about.get("link"))
                        if isinstance(about, dict)
                        else None
                    ) or token_offer.get("url")
                    detail_stored = (
                        self.specification_store.lookup(
                            component, detail_identifiers
                        )
                        if self.specification_store is not None
                        and has_exact_identity(detail_identifiers)
                        else None
                    )
                    enrichment = self.enricher.enrich(
                        component,
                        {
                            **candidate["features"],
                            **(detail_stored["features"] if detail_stored else {}),
                        },
                        detail["details"],
                        source_url=detail_source_url,
                        known_model=candidate["name"]
                        if candidate.get("reference_match_status")
                        == "REVIEW_REFERENCE"
                        else None,
                    )
                    candidate["identifiers"] = {
                        **candidate.get("identifiers", {}),
                        **detail_identifiers,
                    }
                except SearchError as exc:
                    status["api_calls"]["product_detail_failures"] += 1
                    if exc.provider_attempted:
                        status["api_calls"]["provider_request_attempts"] += 1
                        status["api_calls"]["new_serpapi_calls"] += 1
                        status["api_calls"]["failed_provider_calls"] += 1
                    errors.append(
                        {
                            "component": component,
                            "stage": "product_detail",
                            "code": exc.code,
                            "message": str(exc),
                        }
                    )
            candidate["features"] = self._model_features(
                component,
                enrichment["features"],
                candidate.get("identifiers"),
            )
            candidate["specification_status"] = enrichment["status"]
            candidate["compatibility_evidence"] = enrichment["evidence"]
            candidate["missing_compatibility_fields"] = enrichment["missing_fields"]
            candidate["minimum_requirement_status"] = self._minimum_status(
                component, candidate["features"], plan["request"]["minimums"]
            )
            if (
                self.specification_store is not None
                and has_exact_identity(candidate.get("identifiers"))
                and enrichment["evidence"]
            ):
                extracted_features = {
                    field: enrichment["features"][field]
                    for field in enrichment["evidence"]
                    if field in enrichment["features"]
                }
                saved = self.specification_store.upsert(
                    component,
                    candidate["identifiers"],
                    extracted_features,
                    enrichment["evidence"],
                    source_type="serpapi_immersive_product",
                    source_url=(
                        next(
                            (
                                row.get("source_url")
                                for row in enrichment["evidence"].values()
                                if row.get("source_url")
                            ),
                            None,
                        )
                        or candidate["offers"][0].get("url")
                        if candidate["offers"]
                        else None
                    ),
                    status=enrichment["status"],
                )
                candidate["local_specification_id"] = saved["spec_id"]
                status["api_calls"]["local_specification_writes"] += 1
            if (
                self.icecat is not None
                and self.icecat.configured
                and self.specification_store is not None
                and candidate["missing_compatibility_fields"]
                and self.icecat.can_lookup(candidate.get("identifiers"))
                and icecat_counts[component] < ICECAT_LIMIT_PER_COMPONENT
            ):
                icecat_counts[component] += 1
                status["api_calls"]["open_icecat_requests"] += 1
                try:
                    lookup = self.icecat.lookup(candidate["identifiers"])
                    if lookup.get("cached"):
                        status["api_calls"]["open_icecat_cache_hits"] += 1
                    else:
                        status["api_calls"]["open_icecat_calls"] += 1
                    if lookup.get("found"):
                        candidate["identifiers"] = {
                            **candidate.get("identifiers", {}),
                            **{
                                key: value
                                for key, value in lookup.get(
                                    "identifiers", {}
                                ).items()
                                if value
                            },
                        }
                        icecat_enrichment = self.enricher.enrich(
                            component,
                            {},
                            lookup["details"],
                            source_url=lookup.get("source_url"),
                            source_type="open_icecat",
                        )
                        if icecat_enrichment["evidence"]:
                            saved = self.specification_store.upsert(
                                component,
                                candidate["identifiers"],
                                icecat_enrichment["features"],
                                icecat_enrichment["evidence"],
                                source_type="open_icecat",
                                source_url=lookup.get("source_url"),
                                status=icecat_enrichment["status"],
                            )
                            candidate["local_specification_id"] = saved["spec_id"]
                            candidate["features"] = self._model_features(
                                component,
                                {**candidate["features"], **saved["features"]},
                                candidate["identifiers"],
                            )
                            rechecked = self.enricher.enrich(
                                component, candidate["features"], None
                            )
                            candidate["specification_status"] = rechecked["status"]
                            candidate["missing_compatibility_fields"] = rechecked[
                                "missing_fields"
                            ]
                            candidate["compatibility_evidence"] = {
                                **candidate["compatibility_evidence"],
                                **saved["evidence"],
                            }
                            candidate["minimum_requirement_status"] = (
                                self._minimum_status(
                                    component,
                                    candidate["features"],
                                    plan["request"]["minimums"],
                                )
                            )
                            status["api_calls"]["local_specification_writes"] += 1
                            status["api_calls"]["open_icecat_matches"] += 1
                        else:
                            status["api_calls"]["open_icecat_not_found"] += 1
                    else:
                        status["api_calls"]["open_icecat_not_found"] += 1
                except IcecatError as exc:
                    status["api_calls"]["open_icecat_failures"] += 1
                    errors.append(
                        {
                            "component": component,
                            "stage": "open_icecat",
                            "code": "SPECIFICATION_PROVIDER_ERROR",
                            "message": str(exc),
                        }
                    )
                status["errors"] = errors
            if candidate["minimum_requirement_status"] == "BELOW_MINIMUM":
                continue
            if candidate["features"]:
                candidate["predictions"] = self._prediction(
                    candidate["component"], candidate["features"]
                )
            retained_candidates.append(candidate)

        records = sorted(
            retained_candidates, key=lambda row: (row["component"], row["name"])
        )
        counts = {
            component: sum(row["component"] == component for row in records)
            for component in REQUIRED_COMPONENTS
        }
        missing_compatibility = [
            component
            for component in REQUIRED_COMPONENTS
            if any(
                row["component"] == component
                and row["missing_compatibility_fields"]
                for row in records
            )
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
                    "Resolve candidates whose compatibility specifications remain UNKNOWN.",
                    "Run the NSGA-II optimization endpoint; only COMPATIBLE combinations can become recommendations.",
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
                    "Start NSGA-II optimization. Every generated combination will be "
                    "verified before it can appear in the Pareto recommendations."
                ),
            }
        )
        self.store.write_status(pool_id, status)
