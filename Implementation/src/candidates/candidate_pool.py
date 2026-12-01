"""Build a reproducible whole-PC candidate snapshot before EA optimization."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from Implementation.src.api.searchapi_client import SearchError, safe_url
from Implementation.src.catalog.specification_enrichment import (
    SpecificationEnricher,
    extract_identifiers,
)
from Implementation.src.catalog.specification_scraper import (
    SpecificationScrapeError,
    SpecificationScraper,
)
from Implementation.src.catalog.specification_store import (
    SpecificationStore,
    has_exact_identity,
    normalize_identifiers,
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
SCRAPE_LIMIT_PER_COMPONENT = 2
MAX_DEPENDENCY_CPU_TARGETS = 2
MAX_COMMERCIAL_REFRESH_REQUESTS = 16
DEPENDENCY_COMPONENTS = ("Motherboard", "Cooler")
TERMINAL_PROVIDER_ERRORS = {
    "SEARCH_AUTHENTICATION_FAILED",
    "SEARCH_QUOTA_EXCEEDED",
}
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
RETRY_QUERIES = {
    "CPU": ("AMD Ryzen desktop processor", "Intel Core desktop processor"),
    "GPU": ("NVIDIA GeForce graphics card", "AMD Radeon graphics card"),
    "Motherboard": ("AM5 motherboard", "LGA1700 motherboard"),
    "RAM": ("DDR4 desktop memory kit", "DDR5 desktop memory kit"),
    "SSD": ("PCIe 4 NVMe SSD", "PCIe 5 NVMe SSD"),
    "PSU": ("ATX modular power supply", "ATX 3.0 power supply"),
    "Case": ("ATX PC case GPU clearance", "ATX PC case cooler clearance"),
    "Cooler": ("AM5 CPU air cooler", "LGA1700 CPU air cooler"),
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


def create_search_plan(
    request: dict,
    components: tuple[str, ...] | list[str] | None = None,
    retry_round: int = 0,
    base_pool_id: str | None = None,
) -> dict:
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
    selected_components = tuple(
        component
        for component in REQUIRED_COMPONENTS
        if components is None or component in components
    )
    if not selected_components:
        raise ValueError("At least one supported component is required")
    searches = []
    profile_bands = _bands(normalized["profile"])
    for component in selected_components:
        for band_number, (lower, upper) in enumerate(profile_bands[component], start=1):
            # Search both currently common desktop-memory standards.  Splitting RAM
            # only by price previously produced a DDR5-only pool, which made every
            # otherwise valid AM4/DDR4 build impossible.  Each standard receives the
            # full RAM discovery range; the EA still enforces the total build budget.
            if component == "RAM":
                lower = profile_bands[component][0][0]
                upper = profile_bands[component][-1][1]
            # A total budget is an upper bound, not a minimum spend per part.
            # Keep inexpensive compatible parts eligible as the budget grows.
            minimum_price = (
                1 if band_number == 1 or component == "RAM"
                else math.ceil(max(1.0, normalized["budget"] * lower))
            )
            maximum_price = max(minimum_price, math.floor(normalized["budget"] * upper))
            condition = (
                f" {normalized['condition']}"
                if normalized["condition"] != "any"
                else ""
            )
            query = SEARCH_QUERIES[component]
            if retry_round:
                query = RETRY_QUERIES[component][band_number - 1]
            elif component == "RAM":
                capacity = normalized["minimums"]["ram_gb"]
                capacity_text = f"{capacity:g}GB" if capacity else ""
                query = (
                    f"desktop {'DDR4' if band_number == 1 else 'DDR5'} "
                    f"memory kit {capacity_text}"
                ).strip()
            if component == "SSD":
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
                query = f"{query} {normalized['minimums']['vram_gb']:g}GB VRAM"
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
    dependency_search_calls = MAX_DEPENDENCY_CPU_TARGETS * sum(
        component in selected_components for component in DEPENDENCY_COMPONENTS
    )
    return {
        "request": normalized,
        "required_components": list(REQUIRED_COMPONENTS),
        "target_components": list(selected_components),
        "retry_round": retry_round,
        "base_pool_id": base_pool_id,
        "searches": searches,
        "listing_search_calls": len(searches),
        "fallback_search_calls": len(selected_components),
        "dependency_search_calls": dependency_search_calls,
        "product_detail_calls": len(selected_components) * DETAIL_LIMIT_PER_COMPONENT,
        "estimated_max_provider_calls": len(searches)
        + len(selected_components)
        + dependency_search_calls
        + len(selected_components) * DETAIL_LIMIT_PER_COMPONENT,
        "call_explanation": (
            f"{len(selected_components)} categories × 2 listing searches, at most "
            "one broader fallback for each target category that returned zero retained "
            "candidates, CPU-aware motherboard/cooler searches when applicable, plus "
            "at most 3 deduplicated product-detail lookups per target category. Valid "
            "cache hits use no new call."
        ),
        "scope_note": (
            "This stage collects offers and enriches explicit structured compatibility "
            "specifications. Missing fields remain UNKNOWN; combinations still need "
            "validator and EA processing."
        ),
    }


def _normalized_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _same_product(left: dict, right: dict) -> bool:
    """Require matching explicit identifiers, and reject contradictions."""
    left, right = normalize_identifiers(left), normalize_identifiers(right)

    def key(value):
        return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())

    if any(
        left.get(field) and right.get(field) and key(left[field]) != key(right[field])
        for field in ("brand", "mpn", "gtin", "provider_product_id")
    ):
        return False
    if left.get("gtin") and key(left["gtin"]) == key(right.get("gtin")):
        return True
    if left.get("provider_product_id") and key(left["provider_product_id"]) == key(
        right.get("provider_product_id")
    ):
        return True
    return bool(
        left.get("brand")
        and key(left["brand"]) == key(right.get("brand"))
        and any(
            left.get(field) and key(left[field]) == key(right.get(field))
            for field in ("mpn", "model")
        )
    )


def _needs_commercial_refresh(candidate: dict, enrichment: dict) -> bool:
    if enrichment.get("missing_fields"):
        return True
    for offer in candidate.get("offers", []):
        try:
            observed = datetime.fromisoformat(str(offer.get("price_observed_at") or ""))
            age = (datetime.now(UTC) - observed).total_seconds()
        except (ValueError, TypeError):
            continue
        if 0 <= age <= 24 * 60 * 60 and offer.get("availability") in {
            "in_stock",
            "out_of_stock",
            "discontinued",
        }:
            return False
    return True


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
            "provider_name": plan.get("provider_name", "Candidate provider"),
            "provider_mode": plan.get("provider_mode", "custom"),
            "retry_round": int(plan.get("retry_round", 0)),
            "base_pool_id": plan.get("base_pool_id"),
            "refresh_only": bool(plan.get("refresh_only")),
            "target_components": plan.get(
                "target_components", list(REQUIRED_COMPONENTS)
            ),
            "progress": {
                "completed_searches": 0,
                "total_searches": len(plan["searches"]),
            },
            "api_calls": {
                "estimated_max_provider_calls": plan["estimated_max_provider_calls"],
                "completed_search_requests": 0,
                "cache_hits": 0,
                "provider_request_attempts": 0,
                "new_provider_calls": 0,
                "successful_new_calls": 0,
                "failed_provider_calls": 0,
                "product_detail_calls": 0,
                "product_detail_requests": 0,
                "product_detail_cache_hits": 0,
                "product_detail_failures": 0,
                "fallback_search_requests": 0,
                "fallback_search_cache_hits": 0,
                "fallback_search_failures": 0,
                "dependency_search_requests": 0,
                "dependency_search_cache_hits": 0,
                "dependency_search_failures": 0,
                "local_specification_hits": 0,
                "local_specification_writes": 0,
            },
            "candidate_counts": {},
            "errors": [],
            "scraper": {
                "attempts": 0,
                "successes": 0,
                "cache_hits": 0,
                "failures": 0,
                "price_updates": 0,
                "fields_added": 0,
            },
            "scraper_errors": [],
            "refresh_report": [],
            "commercial_fallback": {
                "enabled": bool(plan.get("commercial_fallback")),
                "max_requests": plan.get("commercial_max_requests", 0),
                "requests": 0,
                "matched_products": 0,
                "detail_requests": 0,
                "errors": 0,
            },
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
        specification_scraper: SpecificationScraper | None = None,
        commercial_search=None,
    ):
        self.search = search
        self.catalog = catalog
        self.predictor = predictor
        self.store = store
        self.enricher = enricher or SpecificationEnricher()
        self.specification_store = specification_store
        self.specification_scraper = specification_scraper
        self.commercial_search = commercial_search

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
        component: str,
        features: dict,
        identifiers: dict | None,
        model_name: str | None = None,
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
        model_text = f"{model_name or ''} {result.get('model') or ''}".casefold()
        if component == "CPU":
            if "ryzen" in model_text or "amd" in model_text:
                result["vendor"] = "amd"
            elif "intel" in model_text or "core i" in model_text:
                result["vendor"] = "intel"
            if result.get("model"):
                result.setdefault("segment", "Desktop")
        elif component == "GPU":
            if (
                "geforce" in model_text
                or "nvidia" in model_text
                or "quadro" in model_text
            ):
                result["vendor"] = "nvidia"
            elif "radeon" in model_text:
                result["vendor"] = "amd"
            elif "intel arc" in model_text:
                result["vendor"] = "intel"
        elif component == "RAM":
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
                result.setdefault("explicit_pcie_generation", float(match.group(1)))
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

    @staticmethod
    def _dependency_targets(candidates: dict) -> list[dict]:
        """Choose CPUs whose model/socket can guide compatible-part discovery."""

        rows = []
        for candidate in candidates.values():
            if candidate.get("component") != "CPU":
                continue
            features = candidate.get("features") or {}
            model = str(features.get("model") or candidate.get("name") or "").strip()
            socket = str(features.get("socket") or "").strip()
            if not model or not socket:
                continue
            completeness = sum(
                features.get(field) is not None
                for field in ("model", "socket", "tdp_w")
            )
            price = min(
                (
                    float(offer["price"])
                    for offer in candidate.get("offers", [])
                    if isinstance(offer.get("price"), (int, float))
                ),
                default=float("inf"),
            )
            rows.append(
                {
                    "model": model,
                    "socket": socket,
                    "completeness": completeness,
                    "price": price,
                }
            )
        rows.sort(
            key=lambda row: (
                -row["completeness"],
                row["price"],
                row["model"].casefold(),
            )
        )
        selected, seen = [], set()
        for row in rows:
            identity = (row["model"].casefold(), row["socket"].casefold())
            if identity in seen:
                continue
            seen.add(identity)
            selected.append({"model": row["model"], "socket": row["socket"]})
            if len(selected) >= MAX_DEPENDENCY_CPU_TARGETS:
                break
        return selected

    def build(self, pool_id: str, plan: dict) -> None:
        status = self.store.read_status(pool_id)
        status["status"] = "COLLECTING"
        self.store.write_status(pool_id, status)
        candidates: dict[tuple[str, str], dict] = {}
        base_pool_id = plan.get("base_pool_id")
        if base_pool_id:
            base_pool = self.store.read_pool(base_pool_id)
            for candidate in base_pool.get("candidates", []):
                component = candidate.get("component")
                identity = candidate.get("id")
                if component in REQUIRED_COMPONENTS and identity:
                    candidates[(component, identity)] = candidate
        errors = []
        commercial_searched_components: set[str] = set()
        requested_condition = plan["request"]["condition"]
        target_components = tuple(plan.get("target_components") or REQUIRED_COMPONENTS)

        def record_error(error: dict) -> None:
            """Keep one fatal provider error while cached work continues.

            The SearchAPI client opens its in-process circuit breaker after an
            authentication or quota response. Later cache misses therefore do
            not contact the provider and do not need duplicate UI messages.
            """

            if error.get("code") in TERMINAL_PROVIDER_ERRORS and any(
                row.get("code") == error.get("code") for row in errors
            ):
                return
            errors.append(error)

        def commercial_call(method, *args, **kwargs):
            usage = status["commercial_fallback"]
            if usage["requests"] >= usage["max_requests"]:
                raise SearchError(
                    "REFRESH_LIMIT_REACHED", "The refresh call limit was reached."
                )
            usage["requests"] += 1
            try:
                response = method(*args, **kwargs)
            except SearchError as exc:
                usage["errors"] += 1
                if exc.provider_attempted:
                    status["api_calls"]["provider_request_attempts"] += 1
                    status["api_calls"]["new_provider_calls"] += 1
                    status["api_calls"]["failed_provider_calls"] += 1
                raise
            if response.get("cached"):
                status["api_calls"]["cache_hits"] += 1
            else:
                status["api_calls"]["provider_request_attempts"] += 1
                status["api_calls"]["new_provider_calls"] += 1
                status["api_calls"]["successful_new_calls"] += 1
            return response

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
                hashlib.sha256(f"{component}:{exact_identity}".encode()).hexdigest()[
                    :20
                ]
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
                    "dependency_targets": [],
                    "offers": [],
                },
            )
            dependency_target = item_plan.get("dependency_target")
            if (
                dependency_target
                and dependency_target not in record["dependency_targets"]
            ):
                record["dependency_targets"].append(dependency_target)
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
                    status["api_calls"]["new_provider_calls"] += 1
                    status["api_calls"]["successful_new_calls"] += 1
                for listing in response["results"]:
                    if getattr(self.search, "provider_mode", "custom") != "local":
                        listing.setdefault(
                            "price_observed_at", response.get("fetched_at")
                        )
                    retain_listing(item_plan, listing)
            except SearchError as exc:
                if exc.provider_attempted:
                    status["api_calls"]["provider_request_attempts"] += 1
                    status["api_calls"]["new_provider_calls"] += 1
                    status["api_calls"]["failed_provider_calls"] += 1
                record_error(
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
            for component in target_components:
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
                        status["api_calls"]["new_provider_calls"] += 1
                        status["api_calls"]["successful_new_calls"] += 1
                    for listing in response["results"]:
                        if getattr(self.search, "provider_mode", "custom") != "local":
                            listing.setdefault(
                                "price_observed_at", response.get("fetched_at")
                            )
                        retain_listing(fallback_plan, listing)
                except SearchError as exc:
                    status["api_calls"]["fallback_search_failures"] += 1
                    if exc.provider_attempted:
                        status["api_calls"]["provider_request_attempts"] += 1
                        status["api_calls"]["new_provider_calls"] += 1
                        status["api_calls"]["failed_provider_calls"] += 1
                    record_error(
                        {
                            "component": component,
                            "stage": "fallback_search",
                            "code": exc.code,
                            "message": str(exc),
                        }
                    )
                status["errors"] = errors
                self.store.write_status(pool_id, status)

        # Motherboards and coolers are not independent of the CPU.  Once an
        # evidence-backed CPU model/socket is known, issue a small number of
        # targeted searches so the pool has a realistic chance of containing a
        # compatible chain.  Search text is only discovery input; compatibility
        # still requires structured/local evidence later in this method.
        dependency_targets = (
            []
            if plan.get("refresh_only") or plan.get("skip_dependency_search")
            else self._dependency_targets(candidates)
        )
        dependency_plans = []
        for target in dependency_targets:
            for component in DEPENDENCY_COMPONENTS:
                if component not in target_components:
                    continue
                component_plans = [
                    row for row in plan["searches"] if row["component"] == component
                ]
                subject = (
                    f"{target['model']} {target['socket']} compatible"
                    if component == "Motherboard"
                    else f"{target['socket']} compatible"
                )
                if requested_condition != "any":
                    subject = f"{subject} {requested_condition}"
                dependency_plans.append(
                    {
                        "component": component,
                        "band": "cpu_dependency",
                        "query": subject,
                        "min_price": min(row["min_price"] for row in component_plans),
                        "max_price": max(row["max_price"] for row in component_plans),
                        "limit": 20,
                        "dependency_target": target,
                    }
                )
        if dependency_plans:
            base_completed = status["progress"]["completed_searches"]
            status["progress"]["total_searches"] = base_completed + len(
                dependency_plans
            )
            self.store.write_status(pool_id, status)
        for dependency_index, dependency_plan in enumerate(dependency_plans, start=1):
            status["api_calls"]["dependency_search_requests"] += 1
            try:
                response = self.search.search(
                    dependency_plan["query"],
                    dependency_plan["component"],
                    plan["request"]["country"],
                    dependency_plan["limit"],
                    location=plan["request"]["location"],
                    min_price=dependency_plan["min_price"],
                    max_price=dependency_plan["max_price"],
                    sort_by=None,
                )
                if response["cached"]:
                    status["api_calls"]["cache_hits"] += 1
                    status["api_calls"]["dependency_search_cache_hits"] += 1
                else:
                    status["api_calls"]["provider_request_attempts"] += 1
                    status["api_calls"]["new_provider_calls"] += 1
                    status["api_calls"]["successful_new_calls"] += 1
                for listing in response["results"]:
                    if getattr(self.search, "provider_mode", "custom") != "local":
                        listing.setdefault(
                            "price_observed_at", response.get("fetched_at")
                        )
                    retain_listing(dependency_plan, listing)
            except SearchError as exc:
                status["api_calls"]["dependency_search_failures"] += 1
                if exc.provider_attempted:
                    status["api_calls"]["provider_request_attempts"] += 1
                    status["api_calls"]["new_provider_calls"] += 1
                    status["api_calls"]["failed_provider_calls"] += 1
                record_error(
                    {
                        "component": dependency_plan["component"],
                        "stage": "cpu_dependency_search",
                        "target": dependency_plan["dependency_target"],
                        "code": exc.code,
                        "message": str(exc),
                    }
                )
            status["progress"]["completed_searches"] = base_completed + dependency_index
            status["api_calls"]["completed_search_requests"] += 1
            status["errors"] = errors
            self.store.write_status(pool_id, status)

        detail_counts = {component: 0 for component in REQUIRED_COMPONENTS}
        scrape_counts = {component: 0 for component in REQUIRED_COMPONENTS}
        retained_candidates = []
        # Spend the limited detail lookups on dependency-targeted boards/coolers
        # first. Broad discovery candidates remain available afterwards.
        ordered_candidates = sorted(
            candidates.values(),
            key=lambda row: (
                int(row.get("detail_lookup_attempts", 0)),
                0 if row.get("dependency_targets") else 1,
                0
                if any(
                    (url := safe_url(offer.get("url")))
                    and urlparse(url).scheme == "https"
                    and not (urlparse(url).hostname or "")
                    .casefold()
                    .endswith(("google.com", "google.ca", "google.co.jp"))
                    for offer in row.get("offers", [])
                )
                else 1,
                row.get("component", ""),
                row.get("name", ""),
            ),
        )
        for candidate in ordered_candidates:
            if (
                plan.get("refresh_only")
                and plan.get("focus_candidate_ids") is not None
                and candidate.get("id") not in plan["focus_candidate_ids"]
            ):
                retained_candidates.append(candidate)
                continue
            candidate["offers"].sort(
                key=lambda offer: (
                    offer.get("price") is None,
                    offer.get("price") or float("inf"),
                )
            )
            component = candidate["component"]
            stored = (
                self.specification_store.lookup(component, candidate.get("identifiers"))
                if self.specification_store is not None
                and has_exact_identity(candidate.get("identifiers"))
                else None
            )
            if stored:
                candidate["features"] = {
                    **candidate["features"],
                    **stored["features"],
                }
                candidate["identifiers"] = {
                    **stored.get("identifiers", {}),
                    **candidate.get("identifiers", {}),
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
            combined_evidence = {
                **(stored.get("evidence", {}) if stored else {}),
                **initial["evidence"],
            }
            scrape_url = next(
                (
                    url
                    for offer in candidate["offers"]
                    if (url := safe_url(offer.get("url")))
                    and urlparse(url).scheme == "https"
                    and not (urlparse(url).hostname or "")
                    .casefold()
                    .endswith(("google.com", "google.ca", "google.co.jp"))
                ),
                None,
            )
            token_offer = next(
                (offer for offer in candidate["offers"] if offer.get("page_token")),
                None,
            )
            if (
                initial["missing_fields"]
                and component in target_components
                and token_offer is not None
                and not plan.get("refresh_only")
                and detail_counts[component]
                < int(
                    plan.get("detail_limit_per_component", DETAIL_LIMIT_PER_COMPONENT)
                )
            ):
                detail_counts[component] += 1
                candidate["detail_lookup_attempts"] = (
                    int(candidate.get("detail_lookup_attempts", 0)) + 1
                )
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
                        status["api_calls"]["new_provider_calls"] += 1
                        status["api_calls"]["successful_new_calls"] += 1
                    detail_identifiers = {
                        **extract_identifiers(token_offer),
                        **extract_identifiers({}, detail["details"]),
                    }
                    if not _same_product(
                        candidate.get("identifiers", {}), detail_identifiers
                    ):
                        raise SearchError(
                            "PRODUCT_IDENTITY_MISMATCH",
                            "The product details could not be matched to this candidate; specifications were not applied.",
                            422,
                        )
                    direct_offers = detail["details"].get("offers", [])
                    scrape_url = next(
                        (
                            safe_url(row.get("link"))
                            for row in direct_offers
                            if isinstance(row, dict) and safe_url(row.get("link"))
                        ),
                        scrape_url,
                    )
                    product_results = detail["details"].get("product_results", {})
                    about = (
                        product_results.get("about_the_product", {})
                        if isinstance(product_results, dict)
                        else {}
                    )
                    product = detail["details"].get("product", {})
                    detail_source_url = (
                        scrape_url
                        or (
                            safe_url(about.get("link"))
                            if isinstance(about, dict)
                            else None
                        )
                        or (
                            safe_url(product.get("link"))
                            if isinstance(product, dict)
                            else None
                        )
                        or token_offer.get("url")
                    )
                    detail_stored = (
                        self.specification_store.lookup(component, detail_identifiers)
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
                        if candidate.get("reference_match_status") == "REVIEW_REFERENCE"
                        else None,
                    )
                    combined_evidence.update(enrichment["evidence"])
                    candidate["identifiers"] = {
                        **candidate.get("identifiers", {}),
                        **detail_identifiers,
                    }
                except SearchError as exc:
                    status["api_calls"]["product_detail_failures"] += 1
                    if exc.provider_attempted:
                        status["api_calls"]["provider_request_attempts"] += 1
                        status["api_calls"]["new_provider_calls"] += 1
                        status["api_calls"]["failed_provider_calls"] += 1
                    record_error(
                        {
                            "component": component,
                            "stage": "product_detail",
                            "code": exc.code,
                            "message": str(exc),
                        }
                    )
            focus_ids = plan.get("focus_candidate_ids")
            is_refresh_target = not plan.get("refresh_only") or (
                component in target_components
                and (focus_ids is None or candidate["id"] in focus_ids)
            )
            if plan.get("refresh_only") and is_refresh_target and not scrape_url:
                status["refresh_report"].append(
                    {
                        "component": component,
                        "candidate": candidate["name"],
                        "status": "NO_DIRECT_PRODUCT_URL",
                        "message": "A direct product page is required; a search page cannot confirm price or stock.",
                    }
                )
            identifiers = candidate.get("identifiers", {})
            verifiable_identity = bool(
                identifiers.get("gtin")
                or identifiers.get("brand")
                and (identifiers.get("mpn") or identifiers.get("model"))
            )
            if (
                plan.get("refresh_only")
                and is_refresh_target
                and scrape_url
                and not verifiable_identity
            ):
                status["refresh_report"].append(
                    {
                        "component": component,
                        "candidate": candidate["name"],
                        "status": "IDENTITY_REQUIRED",
                        "message": "GTIN or brand plus exact model/MPN is needed to verify this product.",
                    }
                )
            if (
                self.specification_scraper is not None
                and component in target_components
                and is_refresh_target
                and scrape_url is not None
                and (not plan.get("refresh_only") or verifiable_identity)
                and scrape_counts[component] < SCRAPE_LIMIT_PER_COMPONENT
            ):
                scrape_counts[component] += 1
                status["scraper"]["attempts"] += 1
                try:
                    before = set(enrichment["features"])
                    scraped = self.specification_scraper.scrape(
                        component,
                        scrape_url,
                        candidate.get("identifiers", {}),
                        enrichment["features"],
                        known_model=candidate["name"]
                        if candidate.get("reference_match_status") == "REVIEW_REFERENCE"
                        else None,
                        force_refresh=bool(plan.get("refresh_only")),
                        allow_commercial=plan.get("allow_commercial_scraping", True),
                    )
                    enrichment = scraped
                    combined_evidence.update(scraped["evidence"])
                    candidate["identifiers"] = scraped["identifiers"]
                    status["scraper"]["successes"] += 1
                    status["scraper"]["cache_hits"] += int(scraped["cached"])
                    status["scraper"]["fields_added"] += len(
                        set(scraped["features"]) - before
                    )
                    update = scraped.get("offer_update")
                    price_applied = False
                    if update:
                        for offer in candidate["offers"]:
                            if (
                                offer.get("url") == scrape_url
                                and offer.get("currency") == update["currency"]
                            ):
                                offer.update(update)
                                offer["price_observed_at"] = scraped["retrieved_at"]
                                offer["price_source"] = "identity_verified_product_page"
                                status["scraper"]["price_updates"] = (
                                    status["scraper"].get("price_updates", 0) + 1
                                )
                                price_applied = True
                    if plan.get("refresh_only"):
                        complete_offer = price_applied and update.get(
                            "availability"
                        ) in {"in_stock", "out_of_stock", "discontinued"}
                        status["refresh_report"].append(
                            {
                                "component": component,
                                "candidate": candidate["name"],
                                "status": "CHECKED"
                                if complete_offer
                                else "STOCK_UNKNOWN"
                                if price_applied
                                else "PRICE_NOT_AVAILABLE",
                                "message": "Product identity, price and stock were checked."
                                if complete_offer
                                else "Price was checked, but stock is unknown."
                                if price_applied
                                else "The page did not expose a matching unambiguous price in the expected currency; verify it manually.",
                            }
                        )
                except SpecificationScrapeError as exc:
                    status["scraper"]["failures"] += 1
                    if len(status["scraper_errors"]) < 20:
                        status["scraper_errors"].append(
                            {
                                "component": component,
                                "candidate": candidate["name"],
                                "code": exc.code,
                                "message": str(exc),
                            }
                        )
                    if plan.get("refresh_only"):
                        status["refresh_report"].append(
                            {
                                "component": component,
                                "candidate": candidate["name"],
                                "status": exc.code,
                                "message": str(exc),
                            }
                        )
                self.store.write_status(pool_id, status)
            if (
                plan.get("refresh_only")
                and plan.get("commercial_fallback")
                and self.commercial_search is not None
                and is_refresh_target
                and component not in commercial_searched_components
                and _needs_commercial_refresh(candidate, enrichment)
                and status["commercial_fallback"]["requests"]
                < status["commercial_fallback"]["max_requests"]
            ):
                commercial_searched_components.add(component)
                identity = candidate.get("identifiers", {})
                if not has_exact_identity(identity):
                    status["refresh_report"].append(
                        {
                            "component": component,
                            "candidate": candidate["name"],
                            "status": "IDENTITY_REQUIRED",
                            "message": "A product ID, GTIN or exact brand and model is needed before a commercial result can be matched.",
                        }
                    )
                elif getattr(self.commercial_search, "provider_blocked", False):
                    status["refresh_report"].append(
                        {
                            "component": component,
                            "candidate": candidate["name"],
                            "status": "COMMERCIAL_UNAVAILABLE",
                            "message": "The search provider is blocked after an authentication or quota error.",
                        }
                    )
                else:
                    try:
                        query = (
                            str(candidate.get("name") or "")
                            .replace("_", " ")
                            .strip()[:160]
                        )
                        response = commercial_call(
                            self.commercial_search.search,
                            query,
                            component,
                            plan["request"]["country"],
                            10,
                            location=plan["request"].get("location"),
                        )
                        matched = next(
                            (
                                row
                                for row in response.get("results", [])
                                if _same_product(identity, extract_identifiers(row))
                                and row.get("currency") == plan["request"]["currency"]
                                and safe_url(row.get("url"))
                                and isinstance(row.get("price"), (int, float))
                                and not isinstance(row.get("price"), bool)
                                and math.isfinite(row["price"])
                                and row["price"] > 0
                                and self._condition_allowed(requested_condition, row)
                            ),
                            None,
                        )
                        if matched is None:
                            status["refresh_report"].append(
                                {
                                    "component": component,
                                    "candidate": candidate["name"],
                                    "status": "NO_EXACT_COMMERCIAL_MATCH",
                                    "message": "Commercial search found no result with matching product identifiers; no listing was attached.",
                                }
                            )
                        else:
                            status["commercial_fallback"]["matched_products"] += 1
                            matched = dict(matched)
                            matched["price_observed_at"] = response.get("fetched_at")
                            matched["availability"] = "unknown"
                            matched["price_source"] = "commercial_search"
                            candidate["offers"].append(matched)
                            status["refresh_report"].append(
                                {
                                    "component": component,
                                    "candidate": candidate["name"],
                                    "status": "COMMERCIAL_MATCH",
                                    "message": "An exact product listing was found; stock and remaining compatibility details still require confirmation.",
                                }
                            )
                            token = matched.get("page_token")
                            if (
                                token
                                and status["commercial_fallback"]["requests"]
                                < status["commercial_fallback"]["max_requests"]
                            ):
                                status["commercial_fallback"]["detail_requests"] += 1
                                status["api_calls"]["product_detail_requests"] += 1
                                try:
                                    detail = commercial_call(
                                        self.commercial_search.product_details,
                                        token,
                                        plan["request"]["country"],
                                    )
                                except SearchError:
                                    status["api_calls"]["product_detail_failures"] += 1
                                    raise
                                if detail.get("cached"):
                                    status["api_calls"][
                                        "product_detail_cache_hits"
                                    ] += 1
                                else:
                                    status["api_calls"]["product_detail_calls"] += 1
                                detail_ids = extract_identifiers(
                                    {}, detail.get("details", {})
                                )
                                combined_ids = {
                                    **extract_identifiers(matched),
                                    **detail_ids,
                                }
                                if not _same_product(identity, combined_ids):
                                    status["refresh_report"].append(
                                        {
                                            "component": component,
                                            "candidate": candidate["name"],
                                            "status": "DETAIL_IDENTITY_MISMATCH",
                                            "message": "Product-detail identifiers conflict; its specifications were not applied.",
                                        }
                                    )
                                else:
                                    enrichment = self.enricher.enrich(
                                        component,
                                        enrichment["features"],
                                        detail["details"],
                                        source_url=matched.get("url"),
                                        source_type="searchapi_google_product",
                                    )
                                    combined_evidence.update(enrichment["evidence"])
                                    candidate["identifiers"] = {
                                        **identity,
                                        **combined_ids,
                                    }
                    except SearchError as exc:
                        record_error(
                            {
                                "component": component,
                                "stage": "commercial_fallback",
                                "code": exc.code,
                                "message": str(exc),
                            }
                        )
                        status["refresh_report"].append(
                            {
                                "component": component,
                                "candidate": candidate["name"],
                                "status": exc.code,
                                "message": str(exc),
                            }
                        )
                    self.store.write_status(pool_id, status)
            candidate["features"] = self._model_features(
                component,
                enrichment["features"],
                candidate.get("identifiers"),
                candidate.get("name"),
            )
            candidate["specification_status"] = enrichment["status"]
            candidate["compatibility_evidence"] = combined_evidence
            candidate["missing_compatibility_fields"] = enrichment["missing_fields"]
            candidate["minimum_requirement_status"] = self._minimum_status(
                component, candidate["features"], plan["request"]["minimums"]
            )
            if (
                self.specification_store is not None
                and has_exact_identity(candidate.get("identifiers"))
                and combined_evidence
            ):
                for source_type in {
                    row.get("source_type", "searchapi_google_product")
                    for row in combined_evidence.values()
                }:
                    source_evidence = {
                        field: row
                        for field, row in combined_evidence.items()
                        if row.get("source_type", "searchapi_google_product")
                        == source_type
                        and field in enrichment["features"]
                    }
                    if not source_evidence:
                        continue
                    source_features = {
                        field: enrichment["features"][field]
                        for field in source_evidence
                    }
                    source_url = next(
                        (
                            row.get("source_url")
                            for row in source_evidence.values()
                            if row.get("source_url")
                        ),
                        None,
                    )
                    saved = self.specification_store.upsert(
                        component,
                        candidate["identifiers"],
                        source_features,
                        source_evidence,
                        source_type=source_type,
                        source_url=source_url,
                        status=enrichment["status"],
                    )
                    candidate["local_specification_id"] = saved["spec_id"]
                    status["api_calls"]["local_specification_writes"] += 1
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
                and row.get("missing_compatibility_fields", [])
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
                "status": "PARTIAL" if errors or any(not counts[c] for c in plan.get("target_components", REQUIRED_COMPONENTS)) else "COLLECTED",
                "completed_at": datetime.now(UTC).isoformat(),
                "candidate_counts": counts,
                "candidate_total": len(records),
                "compatibility_enrichment_required": missing_compatibility,
                "ready_for_ea": False,
                "next_step": (
                    "Run NSGA-II to check recorded constraints; review any remaining "
                    "unknown prices, stock, BIOS, and physical clearances."
                ),
            }
        )
        self.store.write_status(pool_id, status)
