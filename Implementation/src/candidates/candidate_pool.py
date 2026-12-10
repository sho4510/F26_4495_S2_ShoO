"""Build a reproducible whole-PC candidate snapshot before EA optimization."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from Implementation.src.api.searchapi_client import SearchError, safe_url
from Implementation.src.catalog.specification_enrichment import (
    REQUIRED_FIELDS,
    SpecificationEnricher,
    extract_identifiers,
)
from Implementation.src.catalog.specification_scraper import (
    SpecificationScrapeError,
    SpecificationScraper,
)
from Implementation.src.catalog.specification_store import (
    SpecificationIdentityConflict,
    SpecificationStore,
    has_exact_identity,
    normalize_identifiers,
    sanitize_specifications,
)
from Implementation.src.candidates.job_control import JobControl, JobCancelled, JobDeadlineExceeded

CURRENCY_BY_COUNTRY = {"ca": "CAD", "us": "USD", "jp": "JPY"}


def sanitize_candidate_snapshot(candidate: dict, specification_store=None) -> dict:
    """Keep invalid saved measurements from re-entering a new candidate pool."""
    result = dict(candidate)
    component = result.get("component")
    features, evidence, issues = sanitize_specifications(component,
        result.get("features"), result.get("compatibility_evidence"), result.get("identifiers"))
    stored = specification_store.lookup(component, result.get("identifiers")) if specification_store is not None else None
    if stored:
        for issue in stored.get("sanitization_issues", []):
            field = issue.get("field")
            candidate_source = evidence.get(field)
            independent_source = isinstance(candidate_source, dict) and candidate_source.get("source_value")
            if not independent_source:
                # A saved offer can carry an older copy of the database field
                # without its source text. Use the sanitized database value,
                # including a conservative generic interface, rather than let
                # the stale inferred value bypass the read-time correction.
                if field in stored.get("features", {}):
                    features[field] = stored["features"][field]
                    if field in stored.get("evidence", {}):
                        evidence[field] = stored["evidence"][field]
                else:
                    features.pop(field, None)
                    evidence.pop(field, None)
        issues.extend(stored.get("sanitization_issues", []))
    combined = list(result.get("sanitization_issues") or []) + issues
    unique = {(row.get("field"), row.get("code")): row for row in combined if isinstance(row, dict)}
    identifiers = normalize_identifiers(result.get("identifiers", {}))
    for key, issue in list(unique.items()):
        field = issue.get("field")
        resolved = bool(identifiers.get("gtin") or identifiers.get("brand") and identifiers.get("mpn")) if field == "identifiers" else field in features and bool(evidence.get(field))
        unique[key] = {**issue, "resolved": resolved}
    result.update(features=features, compatibility_evidence=evidence,
        sanitization_issues=list(unique.values()))
    return result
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
    "SEARCH_NOT_CONFIGURED",
    "SEARCH_AUTHENTICATION_FAILED",
    "SEARCH_QUOTA_EXCEEDED",
    "SEARCH_LIMIT_REACHED",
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
        "compatibility_policy": request.get("compatibility_policy") or "exploratory",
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


def _verified_intel_10105f_socket(component: str, reference: object,
                                 reference_status: object, features: dict) -> dict:
    """Return manufacturer evidence only for the exact reviewed CPU reference.

    Older local snapshots incorrectly assigned this CPU an LGA1156 socket. The
    selected benchmark reference and model must both be the exact F variant;
    a product title alone or a different CPU must never trigger this correction.
    """
    if component != "CPU" or reference_status != "REVIEW_REFERENCE":
        return {}
    aliases = {"intel core i3 10105f", "core i3 10105f"}
    if _normalized_title(str(reference or "")) not in aliases:
        return {}
    model = features.get("model")
    if model and _normalized_title(str(model)) not in aliases:
        return {}
    vendor = str(features.get("vendor") or "intel").casefold()
    if vendor != "intel":
        return {}
    path = Path(__file__).resolve().parents[2] / "data/catalog/manufacturer_verified_specs.json"
    try:
        payload = json.loads(path.read_text())
        record = next(
            row for row in payload["records"]
            if row.get("component") == "CPU"
            and row.get("source_type") == "manufacturer"
            and _normalized_title(str(row.get("identifiers", {}).get("model") or "")) == "intel core i3 10105f"
        )
        socket = record["features"]["socket"]
        evidence = record["evidence"]["socket"]
        if socket != "LGA1200" or evidence.get("source_value") != "FCLGA1200":
            return {}
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        return {}
    features["socket"] = socket
    return {"socket": dict(evidence)}


def _candidate_identity(component: str, listing: dict, identifiers: dict) -> str:
    """Keep generic benchmark matches separate unless a product SKU is known.

    A provider's opaque product ID can refer to a family of board variants; it
    is not sufficient on its own to group listings as the same physical item.
    """
    identifiers = normalize_identifiers(identifiers)
    gtin = identifiers.get("gtin")
    brand = identifiers.get("brand")
    model = identifiers.get("mpn") or identifiers.get("model")
    if gtin:
        identity = f"{component}:{gtin}"
    elif brand and model:
        identity = json.dumps(
            [component, re.sub(r"[^a-z0-9]+", "", brand.casefold()),
             re.sub(r"[^a-z0-9]+", "", model.casefold())],
            separators=(",", ":"),
        )
    else:
        identity = json.dumps(
            [component, _normalized_title(str(listing.get("title") or "")),
             _normalized_title(str(listing.get("merchant") or "")),
             str(listing.get("id") or ""), str(listing.get("url") or "")],
            ensure_ascii=False, separators=(",", ":"),
        )
    return hashlib.sha256(identity.encode()).hexdigest()[:20]


def _same_product(left: dict, right: dict) -> bool:
    """Require matching explicit identifiers, and reject contradictions."""
    left, right = normalize_identifiers(left), normalize_identifiers(right)

    def key(value):
        return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())

    def equal(field, left_value, right_value):
        left_key, right_key = key(left_value), key(right_value)
        if field == "gtin":
            left_key, right_key = left_key.lstrip("0"), right_key.lstrip("0")
        return bool(left_key and left_key == right_key)

    if any(
        left.get(field) and right.get(field) and not equal(field, left[field], right[field])
        for field in ("brand", "mpn", "gtin", "provider_product_id")
    ):
        return False
    if left.get("gtin") and equal("gtin", left["gtin"], right.get("gtin")):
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
            "dynamic_online_search": bool(plan.get("dynamic_online_search")),
            "include_saved_offers": bool(plan.get("include_saved_offers")),
            "retry_round": int(plan.get("retry_round", 0)),
            "repair_round": int(plan.get("repair_round", 0)),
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
            "current_activity": {
                "kind": "queued",
                "message": "Waiting to start",
                "component": None,
                "query": None,
                "url": None,
                "result_count": None,
                "fields_added": None,
            },
            "activity_log": [],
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
        status["updated_at"] = datetime.now(UTC).isoformat()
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
        local_inventory=None,
        job_control: JobControl | None = None,
    ):
        self.search = search
        self.catalog = catalog
        self.predictor = predictor
        self.store = store
        self.enricher = enricher or SpecificationEnricher()
        self.specification_store = specification_store
        self.specification_scraper = specification_scraper
        self.commercial_search = commercial_search
        self.local_inventory = local_inventory
        self.job_control = job_control
        self._active_pool_id = None
        self._active_status = None
        self._partial_candidates = {}
        self._enrichment_budget = None
        self._page_proxy_limit = None

    def _enrichment_used(self) -> int:
        calls = (self._active_status or {}).get("commercial_fallback", {}).get("new_calls", 0)
        calls = max(int(calls), int(getattr(self.commercial_search, "request_attempts", 0)))
        return calls + int(getattr(self.specification_scraper, "scraperapi_attempts", 0))

    def _publish_enrichment_usage(self) -> None:
        if self._active_status is not None and self._enrichment_budget is not None:
            used = self._enrichment_used()
            self._active_status["enrichment_usage"] = {"max_new_provider_calls": self._enrichment_budget,
                "new_provider_calls": used, "remaining": max(0, self._enrichment_budget - used)}
            if (getattr(self.specification_scraper, "scraperapi_blocked", False)
                    or getattr(self.commercial_search, "provider_blocked", False)):
                self._active_status["enrichment_usage"]["provider_blocked"] = True

    def _checkpoint(self, phase: str) -> None:
        if self._active_status is not None:
            self._active_status["phase"] = phase
            self._publish_enrichment_usage()
            self.store.write_status(self._active_pool_id, self._active_status)
        self.job_control.checkpoint(phase)

    def _operation(self, phase: str, method, *args, **kwargs):
        if phase == "product_page" and self._enrichment_budget is not None and self.specification_scraper is not None:
            current = int(getattr(self.specification_scraper, "scraperapi_attempts", 0))
            if hasattr(self.specification_scraper, "scraperapi_limit"):
                self.specification_scraper.scraperapi_limit = min(self._page_proxy_limit,
                    current + max(0, self._enrichment_budget - self._enrichment_used()))
        self._checkpoint(phase)
        result = method(*args, **kwargs)
        # Retain a response that finished while cancellation was requested;
        # the next operation/finalization checkpoint stops further work.
        self._publish_enrichment_usage()
        self.store.write_status(self._active_pool_id, self._active_status)
        return result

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

    def _manufacturer_cpu_fields(self, candidate: dict) -> dict:
        """Reuse CPU-chip facts only for an exact canonical manufacturer model."""
        if candidate.get("component") != "CPU" or self.specification_store is None:
            return candidate
        features = dict(candidate.get("features") or {})
        model = str(features.get("model") or "").strip()
        if not model:
            return candidate
        vendor = str(features.get("vendor") or candidate.get("identifiers", {}).get("brand") or "").casefold()
        brand = "AMD" if vendor == "amd" else "Intel" if vendor == "intel" else None
        if not brand:
            return candidate
        stored = self.specification_store.lookup("CPU", {"brand": brand, "model": model})
        if not stored:
            return candidate
        evidence = dict(candidate.get("compatibility_evidence") or {})
        for field in ("model", "socket", "tdp_w", "max_turbo_power_w"):
            proof = stored.get("evidence", {}).get(field) or {}
            host = (urlparse(str(proof.get("source_url") or "")).hostname or "").casefold()
            manufacturer = host in {"amd.com", "www.amd.com", "intel.com", "www.intel.com"}
            if field in stored.get("features", {}) and manufacturer and proof.get("source_type") in {"manufacturer", "manufacturer_page", "manual_verified"}:
                features[field] = stored["features"][field]
                evidence[field] = proof
        return {**candidate, "features": features, "compatibility_evidence": evidence}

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

    def _discovered_candidate(self, original: dict, lead: dict, detail: dict,
                              request: dict, scraped: dict | None = None) -> dict | None:
        """Create an independently identified product without reusing its old price."""
        identifiers = normalize_identifiers(extract_identifiers({}, detail.get("details", {})))
        if not (identifiers.get("gtin") or identifiers.get("brand") and
                (identifiers.get("mpn") or identifiers.get("model"))):
            return None
        source_url = safe_url(detail.get("source_url"))
        title = str(detail.get("title") or lead.get("title") or "").strip()[:500]
        if not source_url or not title:
            return None
        component = original["component"]
        same_product = _same_product(original.get("identifiers", {}), identifiers)
        match = self.catalog.match(component, title) if self.catalog is not None and component in PERFORMANCE_COMPONENTS else {}
        if match.get("status") == "SYSTEM_OR_BUNDLE":
            return None
        reference = match.get("candidate") or {}
        features = dict(reference.get("features") or {})
        if not same_product and component in {"RAM", "SSD", "HDD"}:
            for field in ("capacity_gb", "capacity_reported", "module_count"):
                features.pop(field, None)
        evidence = {}
        if same_product:
            features.update(original.get("features") or {})
            evidence.update(original.get("compatibility_evidence") or {})
        stored = self.specification_store.lookup(component, identifiers) if self.specification_store is not None else None
        if stored:
            features.update(stored["features"])
            evidence.update(stored.get("evidence") or {})
        if scraped:
            features.update(scraped.get("features") or {})
            evidence.update(scraped.get("evidence") or {})
        enriched = self.enricher.enrich(component, features, detail.get("details", {}),
            source_url=source_url, known_model=reference.get("name"),
            source_type=(scraped or {}).get("source_type") or "scraperapi_amazon_product")
        evidence.update(enriched["evidence"])
        features = self._model_features(component, enriched["features"], identifiers, title)
        identity = _candidate_identity(component, {"title": title, "url": source_url}, identifiers)
        if not same_product and identity == original.get("id"):
            identity = hashlib.sha256(json.dumps([component, identifiers, source_url], sort_keys=True).encode()).hexdigest()[:20]
        page_offer = (scraped or {}).get("offer_update") or {}
        provider_offer = detail.get("offer") or {}
        observed = (scraped or {}).get("retrieved_at") or detail.get("fetched_at")
        offer_data = page_offer or provider_offer
        price_source = "identity_verified_product_page" if page_offer else "identity_verified_structured_product"
        currency_source = price_source
        page_asin = re.search(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:/|$)",
            urlparse((scraped or {}).get("source_url") or source_url).path, re.IGNORECASE)
        # Amazon's product API can report '$115.90' without a currency code.
        # The same independently identified ASIN's page can explicitly expose
        # currencyOfPreference=CAD. Join those two observations, never a market
        # guess or a related product's price.
        if (page_offer.get("price") is None and provider_offer.get("price") is not None
                and provider_offer.get("currency") is None
                and page_offer.get("currency") == request["currency"]
                and page_asin and page_asin[1].upper() == str(lead.get("asin") or "").upper()):
            offer_data = {**provider_offer, "currency": page_offer["currency"],
                "availability": page_offer.get("availability") if page_offer.get("availability") in {"in_stock", "out_of_stock", "discontinued"} else provider_offer.get("availability", "unknown"),
                "price_confirmation": "provider_price_with_page_currency"}
            observed = detail.get("fetched_at")
            price_source = "identity_verified_structured_product"
            currency_source = "identity_verified_product_page"
        price = offer_data.get("price")
        offers = []
        if (isinstance(price, (int, float)) and not isinstance(price, bool)
                and math.isfinite(price) and price > 0
                and offer_data.get("currency") == request["currency"]
                and self._condition_allowed(request["condition"], offer_data)):
            host = (urlparse(source_url).hostname or "").casefold().removeprefix("www.")
            offers.append({**offer_data, "title": title, "url": source_url,
                "merchant": "Amazon" if host in {"amazon.ca", "amazon.com", "amazon.co.jp"} else host,
                "product_id": lead.get("asin"),
                "identifiers": identifiers, **identifiers,
                "identity_verified": True,
                "price_observed_at": observed,
                "price_source": price_source,
                "currency_source": currency_source,
                "candidate_source": "independent_product_detail"})
        minimum_status = self._minimum_status(component, features, request["minimums"])
        record = {"id": identity, "component": component, "name": title,
            "features": features, "identifiers": identifiers,
            "reference_match_status": match.get("status", "COMPATIBILITY_DATA_REQUIRED"),
            "specification_status": enriched["status"],
            "compatibility_evidence": evidence,
            "missing_compatibility_fields": enriched["missing_fields"],
            "minimum_requirement_status": minimum_status,
            "predictions": self._prediction(component, features),
            "dependency_targets": [], "offers": offers,
            "discovered_product_url": source_url,
            "discovered_at": observed,
            "price_unavailable_reason": offer_data.get("price_unavailable_reason"),
            "local_specification_id": stored["spec_id"] if stored else None}
        if self.specification_store is not None and evidence:
            for source_type in {row.get("source_type", "scraperapi_amazon_product") for row in evidence.values()}:
                source_evidence = {key: row for key, row in evidence.items()
                    if row.get("source_type", "scraperapi_amazon_product") == source_type and key in features}
                try:
                    saved = self.specification_store.upsert(component, identifiers,
                        {key: features[key] for key in source_evidence}, source_evidence,
                        source_type=source_type,
                        source_url=next((row.get("source_url") for row in source_evidence.values() if row.get("source_url")), source_url),
                        status=enriched["status"])
                except SpecificationIdentityConflict:
                    # A possible cross-product identifier collision cannot be
                    # treated as an exact catalog match or a verified offer.
                    if self._active_status is not None:
                        self._active_status.setdefault("refresh_report", []).append({
                            "component": component,
                            "candidate": title,
                            "status": "SPECIFICATION_IDENTITY_CONFLICT",
                            "message": "Conflicting product identifiers require manual review; this discovery was not added.",
                        })
                        if self._active_pool_id is not None:
                            self.store.write_status(self._active_pool_id, self._active_status)
                    return None
                record["local_specification_id"] = saved["spec_id"]
        record = self._manufacturer_cpu_fields(record)
        record = sanitize_candidate_snapshot(record, self.specification_store)
        record["missing_compatibility_fields"] = [field for field in REQUIRED_FIELDS.get(component, ()) if field not in record["features"]]
        record["specification_status"] = "SOURCE_CONFIRMED" if not record["missing_compatibility_fields"] else "PARTIAL_SPECIFICATIONS"
        record["predictions"] = self._prediction(component, record["features"])
        return record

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
        self._active_pool_id = pool_id
        self.job_control = self.job_control or JobControl(self.store, pool_id)
        self._active_status = self.store.read_status(pool_id)
        self._active_status.update({
            "started_at": datetime.now(UTC).isoformat(),
            "deadline_at": self.job_control.deadline_at,
            "phase": "starting", "request": plan.get("request", {}),
            "retryable": False,
            "stage": "starting",
            "stage_progress": {
                "completed": 0,
                "total": len(plan.get("searches", [])),
                "label": "Preparing searches",
            },
        })
        try:
            self._checkpoint("starting")
            self._build(pool_id, plan)
        except Exception as exc:
            terminal, code, message = (
                ("CANCELLED", "JOB_CANCELLED", "Candidate collection was cancelled. Completed work was saved.")
                if isinstance(exc, JobCancelled) else
                ("INTERRUPTED", "JOB_DEADLINE_EXCEEDED", "Candidate collection reached its time limit. Completed work was saved.")
                if isinstance(exc, JobDeadlineExceeded) else
                ("FAILED", "COLLECTION_FAILED", "Candidate collection could not complete. Completed work was saved; retry the remaining work.")
            )
            if terminal == "FAILED":
                logging.getLogger(__name__).exception("Candidate collection failed for %s", pool_id)
            status = self._active_status
            self._publish_enrichment_usage()
            valid_records = []
            for row in self._partial_candidates.values():
                try:
                    json.dumps(row, allow_nan=False)
                    valid_records.append(row)
                except (TypeError, ValueError):
                    continue
            try:
                self.store.write_pool(pool_id, {
                    "pool_id": pool_id, "request": plan["request"],
                    "collection": {"provider_name": plan.get("provider_name"),
                                   "provider_mode": plan.get("provider_mode"),
                                   "dynamic_online_search": bool(plan.get("dynamic_online_search")),
                                   "include_saved_offers": bool(plan.get("include_saved_offers"))},
                    "created_at": status["created_at"],
                    "completed_at": datetime.now(UTC).isoformat(),
                    "candidates": valid_records,
                    "candidate_counts": {c: sum(r.get("component") == c for r in valid_records) for c in REQUIRED_COMPONENTS},
                    "partial_result": True,
                })
            except (OSError, TypeError, ValueError):
                valid_records = []
            status.update({"status": terminal, "phase": terminal.casefold(),
                "message": message, "error_code": code, "retryable": True,
                "completed_at": datetime.now(UTC).isoformat(),
                "partial_result_available": bool(valid_records),
                "candidate_total": len(valid_records)})
            self.store.write_status(pool_id, status)

    def _build(self, pool_id: str, plan: dict) -> None:
        status = self.store.read_status(pool_id)
        self._active_status = status
        cap = plan.get("enrichment_remaining", plan.get("commercial_max_requests"))
        self._enrichment_budget = max(0, min(MAX_COMMERCIAL_REFRESH_REQUESTS, int(cap))) if cap is not None and (plan.get("commercial_fallback") or "enrichment_remaining" in plan) else None
        self._page_proxy_limit = int(getattr(self.specification_scraper, "scraperapi_limit", 0))
        status["status"] = "COLLECTING"
        status["phase"] = "searching"
        status["stage"] = "searches"
        status["stage_progress"] = {
            "completed": 0,
            "total": len(plan.get("searches", [])),
            "label": "Searching component listings",
        }
        self.store.write_status(pool_id, status)
        candidates: dict[tuple[str, str], dict] = {}
        self._partial_candidates = candidates
        base_pool_id = plan.get("base_pool_id")
        if base_pool_id:
            base_pool = self.store.read_pool(base_pool_id)
            for candidate in base_pool.get("candidates", []):
                candidate = sanitize_candidate_snapshot(candidate, self.specification_store)
                component = candidate.get("component")
                identity = candidate.get("id")
                if component in REQUIRED_COMPONENTS and identity:
                    candidates[(component, identity)] = candidate
        errors = []
        commercial_searched_components: set[str] = set()
        requested_condition = plan["request"]["condition"]
        target_components = tuple(plan.get("target_components") or REQUIRED_COMPONENTS)
        focus_fields = {str(key): list(dict.fromkeys(str(field) for field in fields))
            for key, fields in (plan.get("focus_fields") or {}).items() if isinstance(fields, list)}
        focus_source_urls = {str(key): [url for value in values if (url := safe_url(value))
            and urlparse(url).scheme == "https" and not (urlparse(url).hostname or "").casefold().endswith(("google.com", "google.ca", "google.co.jp"))]
            for key, values in (plan.get("focus_source_urls") or {}).items() if isinstance(values, list)}
        planned_focus_ids = plan.get("focus_candidate_ids")
        focus_ids = (list(dict.fromkeys([identity for identity in (planned_focus_ids or []) if identity in focus_fields]
            + list(focus_fields))) if focus_fields else planned_focus_ids)
        focus_order = {identity: index for index, identity in enumerate(focus_ids or [])}
        if focus_fields:
            status["field_repair"] = {"repair_round": int(plan.get("repair_round", 0)),
                "focus_fields": focus_fields, "max_new_provider_calls": self._enrichment_budget}

        def publish_activity(kind: str, message: str, *, component: str | None = None,
                             query: str | None = None, url: str | None = None,
                             result_count: int | None = None,
                             fields_added: int | None = None,
                             fields: list[str] | None = None) -> None:
            """Publish a user-safe description of the current external work.

            Only search text and source URLs are exposed. Credentials, request
            headers, page tokens, and provider response bodies never enter the
            status file.
            """
            activity = {
                "kind": kind,
                "message": message,
                "component": component,
                "query": str(query)[:180] if query else None,
                # Product URLs can contain tracking tokens or credentials in a
                # query string. Show the source path only in public status.
                "url": urlparse(safe_url(url))._replace(query="", fragment="").geturl() if url and safe_url(url) else None,
                "result_count": result_count,
                "fields_added": fields_added,
                "fields": sorted(fields or [])[:20],
                "started_at": datetime.now(UTC).isoformat(),
            }
            status["current_activity"] = activity
            history = status.setdefault("activity_log", [])
            history.append(activity)
            status["activity_log"] = history[-20:]
            self.store.write_status(pool_id, status)

        def record_error(error: dict) -> None:
            """Keep one fatal provider error while cached work continues.

            The SearchAPI client opens its in-process circuit breaker after an
            authentication or quota response. Later cache misses therefore do
            not contact the provider and do not need duplicate UI messages.
            """

            if error.get("code") in {"AMAZON_LIMIT_REACHED", "REFRESH_LIMIT_REACHED", "SEARCH_LIMIT_REACHED"}:
                limits = status.setdefault("limits_reached", [])
                if not any(row.get("code") == error["code"] for row in limits):
                    limits.append({**error, "message": "The planned request limit was reached. Saved data and completed candidates remain available."})
                return
            if error.get("code") in {"SEARCH_AUTHENTICATION_FAILED", "SEARCH_QUOTA_EXCEEDED"}:
                self._page_proxy_limit = int(getattr(self.specification_scraper, "scraperapi_attempts", 0))
                if hasattr(self.specification_scraper, "scraperapi_limit"):
                    self.specification_scraper.scraperapi_limit = self._page_proxy_limit
            if error.get("code") in TERMINAL_PROVIDER_ERRORS and any(
                row.get("code") == error.get("code") for row in errors
            ):
                return
            errors.append(error)

        def commercial_call(method, *args, **kwargs):
            self._checkpoint("enriching")
            if (getattr(self.specification_scraper, "scraperapi_blocked", False)
                    and str(getattr(self.commercial_search, "provider_mode", "")).startswith("scraperapi")):
                raise SearchError("SEARCH_AUTHENTICATION_FAILED",
                    "Additional ScraperAPI requests stopped after its page service rejected authentication, quota or rate limits.")
            usage = status["commercial_fallback"]
            usage.setdefault("new_calls", 0)
            usage.setdefault("max_operations", 48)
            remaining = max(0, self._enrichment_budget - self._enrichment_used()) if self._enrichment_budget is not None else max(0, usage["max_requests"] - usage["new_calls"])
            if hasattr(self.commercial_search, "request_limit") and hasattr(self.commercial_search, "request_attempts"):
                self.commercial_search.request_limit = min(self.commercial_search.request_limit,
                    self.commercial_search.request_attempts + remaining)
            if ((remaining <= 0 and not hasattr(self.commercial_search, "cache_dir"))
                    or usage["requests"] >= usage["max_operations"]):
                raise SearchError(
                    "REFRESH_LIMIT_REACHED", "The refresh call limit was reached."
                )
            usage["requests"] += 1
            self.store.write_status(pool_id, status)
            try:
                response = self._operation("enriching", method, *args, **kwargs)
            except SearchError as exc:
                if exc.provider_attempted or exc.code not in {"AMAZON_LIMIT_REACHED", "REFRESH_LIMIT_REACHED", "SEARCH_LIMIT_REACHED"}:
                    usage["errors"] += 1
                if exc.provider_attempted:
                    usage["new_calls"] += 1
                    status["api_calls"]["provider_request_attempts"] += 1
                    status["api_calls"]["new_provider_calls"] += 1
                    status["api_calls"]["failed_provider_calls"] += 1
                self._publish_enrichment_usage()
                self.store.write_status(pool_id, status)
                raise
            if response.get("cached"):
                status["api_calls"]["cache_hits"] += 1
            else:
                usage["new_calls"] += 1
                status["api_calls"]["provider_request_attempts"] += 1
                status["api_calls"]["new_provider_calls"] += 1
                status["api_calls"]["successful_new_calls"] += 1
            self._publish_enrichment_usage()
            self.store.write_status(pool_id, status)
            return response

        def eligible(candidate: dict) -> bool:
            from Implementation.src.optimizer.nsga2_optimizer import candidate_readiness_report
            report = candidate_readiness_report({"request": plan["request"], "candidates": [candidate]})
            return report["components"].get(candidate["component"], {}).get("eligible", 0) > 0

        def critical_pending(candidate: dict) -> bool:
            return bool(candidate.get("missing_compatibility_fields")) or any(
                not row.get("resolved") and row.get("field") not in {"identifiers", "exact_board_identity"}
                for row in candidate.get("sanitization_issues", []) if isinstance(row, dict))

        def unresolved_fields(candidate: dict, fields: list[str]) -> list[str]:
            features = candidate.get("features") or {}
            evidence = candidate.get("compatibility_evidence") or {}
            identifiers = normalize_identifiers(candidate.get("identifiers"))
            unresolved = []
            for field in fields:
                if field in {"exact_board_identity", "identifiers"}:
                    complete = bool(identifiers.get("gtin") or identifiers.get("brand") and identifiers.get("mpn"))
                    complete = complete and any(offer.get("identity_verified") for offer in candidate.get("offers", []))
                elif field in {"currency", "priced_offer"}:
                    complete = any(
                        (offer.get("identity_verified") is True or offer.get("price_source") == "identity_verified_product_page")
                        and offer.get("currency") == plan["request"]["currency"]
                        and offer.get("currency_source") not in {"market_inferred_unverified", "market_inferred"}
                        and (field == "currency" or isinstance(offer.get("price"), (int, float))
                            and not isinstance(offer.get("price"), bool) and math.isfinite(offer["price"]) and offer["price"] > 0)
                        for offer in candidate.get("offers", []))
                elif field in {"price", "current_price"}:
                    complete = any(offer.get("identity_verified") and offer.get("price_observed_at")
                        and offer.get("currency") == plan["request"]["currency"] for offer in candidate.get("offers", []))
                elif field in {"stock", "availability"}:
                    complete = any(offer.get("identity_verified") and offer.get("availability") in {"in_stock", "out_of_stock", "discontinued"}
                        for offer in candidate.get("offers", []))
                else:
                    complete = field in features and features[field] is not None and bool(evidence.get(field))
                if not complete:
                    unresolved.append(field)
            return unresolved

        def discover_products(candidate: dict, *, automatic: bool = False,
                              query_override: str | None = None, quality: bool = False) -> None:
            """Try several independently identified listings within one shared cap."""
            component = candidate["component"]
            identity = normalize_identifiers(candidate.get("identifiers", {}))
            brand = identity.get("brand")
            model = identity.get("mpn") or identity.get("model")
            gtin = identity.get("gtin")
            query = query_override or (" ".join(str(x) for x in (brand, model or gtin) if x)
                if gtin or brand and model else str(candidate.get("name") or FALLBACK_QUERIES[component]).replace("_", " ").strip())[:160]
            query = str(query)[:160]
            requested_fields = focus_fields.get(candidate.get("id"), [])
            try:
                publish_activity("search", f"Looking for {component} product pages", component=component, query=query)
                response = commercial_call(self.commercial_search.discover, query, component,
                    plan["request"]["country"], 5, location=plan["request"].get("location"))
                items = [row for row in response.get("results", []) if isinstance(row, dict)]
                publish_activity("search_complete", f"Found {len(items)} possible {component} listings", component=component, query=query, result_count=len(items))
                attempted = set(candidate.get("discovery_attempted_asins") or [])
                items.sort(key=lambda row: row.get("asin") in attempted)
                seen, no_progress = set(), dict(candidate.get("discovery_no_progress") or {})
                if not items:
                    status["refresh_report"].append({"component": component, "candidate": candidate["name"],
                        "status": "NO_RETAIL_LISTING", "message": "No merchant product page was found for this search."})
                for lead in items:
                    asin = lead.get("asin")
                    if not isinstance(asin, str) or asin in seen:
                        continue
                    seen.add(asin)
                    if len(seen) > 3:
                        break
                    self._checkpoint("enriching")
                    status["commercial_fallback"]["detail_requests"] += 1
                    status["api_calls"]["product_detail_requests"] += 1
                    publish_activity("product_detail", f"Checking a {component} listing", component=component, url=lead.get("url"))
                    detail = commercial_call(self.commercial_search.product_details, asin, plan["request"]["country"])
                    attempted.add(asin)
                    candidate["discovery_attempted_asins"] = sorted(attempted)[:20]
                    if detail.get("cached"):
                        status["api_calls"]["product_detail_cache_hits"] += 1
                    else:
                        status["api_calls"]["product_detail_calls"] += 1
                    if detail.get("cached") and detail.get("fetched_at") and no_progress.get(asin) == detail["fetched_at"] and not requested_fields:
                        continue
                    discovered = self._discovered_candidate(candidate, lead, detail, plan["request"])
                    page_ids = (discovered or {}).get("identifiers") or identity
                    if (self.specification_scraper is not None
                            and (discovered is None or not discovered["offers"] or not eligible(discovered)
                                or requested_fields and unresolved_fields(discovered, requested_fields)
                                or quality and critical_pending(discovered))
                            and (page_ids.get("gtin") or page_ids.get("brand") and (page_ids.get("mpn") or page_ids.get("model")))
                            and detail.get("source_url") and scrape_counts[component] < SCRAPE_LIMIT_PER_COMPONENT):
                        page_urls_attempted.add(detail["source_url"])
                        scrape_counts[component] += 1
                        status["scraper"]["attempts"] += 1
                        try:
                            publish_activity("specification_page", f"Reading {component} product specifications", component=component, url=detail["source_url"])
                            scraped = self._operation("product_page", self.specification_scraper.scrape,
                                component, detail["source_url"], page_ids,
                                (discovered or {}).get("features", {}),
                                force_refresh=bool(plan.get("refresh_only") and (not focus_fields or int(plan.get("repair_round", 0)) > 0)),
                                allow_commercial=plan.get("allow_commercial_scraping", True))
                            status["scraper"]["successes"] += 1
                            status["scraper"]["cache_hits"] += int(scraped.get("cached", False))
                            page_detail = {**detail, "source_url": scraped.get("source_url", detail["source_url"]),
                                "details": {**detail.get("details", {}), **scraped["identifiers"]}}
                            discovered = self._discovered_candidate(candidate, lead, page_detail, plan["request"], scraped)
                        except SpecificationScrapeError as exc:
                            publish_activity("error", f"Could not read the {component} product page", component=component, url=detail.get("source_url"))
                            status["scraper"]["failures"] += 1
                            status["scraper_errors"].append({"component": component,
                                "candidate": candidate["name"], "code": exc.code, "message": str(exc)})
                    if discovered is None:
                        no_progress[asin] = detail.get("fetched_at")
                        candidate["discovery_no_progress"] = no_progress
                        status["refresh_report"].append({"component": component, "candidate": candidate["name"],
                            "status": "IDENTITY_REQUIRED", "source_url": detail.get("source_url"),
                            "discovered_title": detail.get("title") or lead.get("title"),
                            "message": "This listing did not expose a GTIN or brand plus exact model; another listing will be tried when the request budget permits."})
                        continue
                    status["commercial_fallback"]["matched_products"] += 1
                    added_fields = len(set(discovered["features"]) - set(candidate.get("features", {})))
                    status["scraper"]["fields_added"] += added_fields
                    publish_activity("specification_complete", f"Found {added_fields} additional {component} specification fields", component=component, url=detail.get("source_url"), fields_added=added_fields, fields=list(set(discovered["features"]) - set(candidate.get("features", {}))))
                    previous = discovered_candidates.get(discovered["id"])
                    if previous is not None:
                        current_urls = {offer.get("url") for offer in discovered["offers"]}
                        discovered["offers"].extend(offer for offer in previous["offers"] if offer.get("url") not in current_urls)
                    if discovered["minimum_requirement_status"] != "BELOW_MINIMUM":
                        discovered_candidates[discovered["id"]] = discovered
                        self._partial_candidates[(component, discovered["id"])] = discovered
                    usable = eligible(discovered)
                    has_price = bool(discovered["offers"])
                    status["scraper"]["price_updates"] += int(has_price)
                    status["refresh_report"].append({"component": component, "candidate": candidate["name"],
                        "status": "NEW_VERIFIED_OFFER" if has_price else "SPECIFICATIONS_UPDATED" if added_fields else "VERIFIED_PRODUCT_NO_PRICE",
                        "source_url": detail.get("source_url"), "discovered_title": discovered["name"],
                        "discovered_model": discovered["identifiers"].get("mpn") or discovered["identifiers"].get("model"),
                        "automatic": automatic,
                        "quality_search": quality,
                        "requested_fields": requested_fields,
                        "unresolved_fields": unresolved_fields(discovered, requested_fields),
                        "message": "An independently identified product and its available specifications were saved. Explicit prices were added when available; unknown fields remain unverified."})
                    if usable and not unresolved_fields(discovered, requested_fields) and (not quality or not critical_pending(discovered)):
                        if requested_fields:
                            status["field_repair"].setdefault("unresolved_fields", {})[candidate["id"]] = []
                            status["field_repair"].setdefault("resolved_candidates", {})[candidate["id"]] = discovered["id"]
                        break
                    no_progress[asin] = detail.get("fetched_at")
                    candidate["discovery_no_progress"] = no_progress
            except SearchError as exc:
                publish_activity("error", f"Could not complete the {component} product search", component=component)
                record_error({"component": component, "stage": "automatic_enrichment" if automatic else "commercial_fallback",
                    "code": exc.code, "message": str(exc)})
                status["refresh_report"].append({"component": component, "candidate": candidate["name"],
                    "status": exc.code, "message": str(exc)})
            self.store.write_status(pool_id, status)

        def discover_retailer_pages(candidate: dict, fields: list[str]) -> bool:
            """Find links only; accept facts from independently identified pages."""
            component = candidate["component"]
            if (component not in {"CPU", "GPU"} or not fields
                    or self.commercial_search is None or not hasattr(self.commercial_search, "discover_pages")
                    or self.specification_scraper is None or scrape_counts[component] >= SCRAPE_LIMIT_PER_COMPONENT
                    or self._enrichment_budget is not None and self._enrichment_used() >= self._enrichment_budget):
                return False
            ids = normalize_identifiers(candidate.get("identifiers", {}))
            exact = bool(ids.get("gtin") or ids.get("brand") and ids.get("mpn"))
            if not exact and not hasattr(self.specification_scraper, "discover_product"):
                return False
            hint = " ".join(str(value) for value in (ids.get("brand"), ids.get("mpn") or ids.get("gtin")) if value)
            hint = hint or str(candidate.get("features", {}).get("model") or candidate.get("name") or "")
            country_label = {"ca": "Canada", "us": "United States", "jp": "Japan"}[plan["request"]["country"]]
            query = f"{hint} {country_label} {component}"[:160]
            tried_urls = set(page_urls_attempted)
            try:
                publish_activity("search", f"Looking for {component} source pages", component=component, query=query)
                response = commercial_call(self.commercial_search.discover_pages,
                    query, component, plan["request"]["country"], 3)
                for lead in response.get("results", []):
                    source_url = safe_url(lead.get("url")) if isinstance(lead, dict) else None
                    if not source_url or source_url in tried_urls or urlparse(source_url).scheme != "https":
                        continue
                    if scrape_counts[component] >= SCRAPE_LIMIT_PER_COMPONENT:
                        break
                    tried_urls.add(source_url)
                    page_urls_attempted.add(source_url)
                    scrape_counts[component] += 1
                    status["scraper"]["attempts"] += 1
                    try:
                        publish_activity("specification_page", f"Reading {component} product specifications", component=component, url=source_url)
                        if hasattr(self.specification_scraper, "discover_product"):
                            scraped = self._operation("product_page", self.specification_scraper.discover_product,
                                component, source_url, force_refresh=False,
                                allow_commercial=plan.get("allow_commercial_scraping", True))
                        else:
                            scraped = self._operation("product_page", self.specification_scraper.scrape,
                                component, source_url, ids, {}, force_refresh=False,
                                allow_commercial=plan.get("allow_commercial_scraping", True))
                        status["scraper"]["successes"] += 1
                        status["scraper"]["cache_hits"] += int(scraped.get("cached", False))
                        observed_details = scraped.get("details") or dict(scraped["identifiers"])
                        detail = {"title": scraped.get("title") or lead.get("title"),
                            "details": observed_details, "source_url": scraped.get("source_url", source_url),
                            "fetched_at": scraped.get("retrieved_at"), "offer": scraped.get("offer_update") or {}}
                        discovered = self._discovered_candidate(candidate, lead, detail, plan["request"], scraped)
                        if discovered is None:
                            continue
                        previous = discovered_candidates.get(discovered["id"])
                        if previous:
                            urls = {offer.get("url") for offer in discovered["offers"]}
                            discovered["offers"].extend(offer for offer in previous["offers"] if offer.get("url") not in urls)
                        if discovered["minimum_requirement_status"] != "BELOW_MINIMUM":
                            discovered_candidates[discovered["id"]] = discovered
                            self._partial_candidates[(component, discovered["id"])] = discovered
                        outstanding = unresolved_fields(discovered, fields)
                        status["commercial_fallback"]["matched_products"] += 1
                        status["scraper"]["fields_added"] += len(set(discovered["features"]) - set(candidate.get("features", {})))
                        status["scraper"]["price_updates"] += int(bool(discovered["offers"]))
                        status["refresh_report"].append({"component": component, "candidate": candidate["name"],
                            "status": "REQUESTED_FIELDS_UPDATED" if not outstanding else "FIELDS_STILL_UNVERIFIED",
                            "source_url": detail["source_url"], "discovered_title": discovered["name"],
                            "requested_fields": fields, "unresolved_fields": outstanding,
                            "message": "An independently identified retailer/manufacturer product page was added; its own specifications and explicit price were used where available."})
                        if not outstanding and eligible(discovered):
                            status["field_repair"].setdefault("resolved_candidates", {})[candidate["id"]] = discovered["id"]
                            status["field_repair"].setdefault("unresolved_fields", {})[candidate["id"]] = []
                            return True
                    except SpecificationScrapeError as exc:
                        publish_activity("error", f"Could not read the {component} product page", component=component, url=source_url)
                        status["scraper"]["failures"] += 1
                        status["scraper_errors"].append({"component": component, "candidate": candidate["name"],
                            "code": exc.code, "message": str(exc), "source_url": source_url})
            except SearchError as exc:
                record_error({"component": component, "stage": "retailer_page_discovery", "code": exc.code, "message": str(exc)})
            self.store.write_status(pool_id, status)
            return False

        def retain_listing(
            item_plan: dict, listing: dict, *, local_fallback: bool = False
        ) -> bool:
            price = listing.get("price")
            if (
                price is None
                or price < item_plan["min_price"]
                or price > item_plan["max_price"]
                or not self._condition_allowed(requested_condition, listing)
            ):
                return False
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
            features = dict(matched["features"]) if matched else {}
            retained_evidence = {}
            if local_fallback or getattr(self.search, "provider_mode", "custom") == "local":
                # These fields are emitted only by our saved-inventory adapter;
                # external provider payloads cannot supply compatibility proof.
                inventory_features = listing.get("inventory_features")
                inventory_evidence = listing.get("inventory_evidence")
                if isinstance(inventory_features, dict) and isinstance(inventory_evidence, dict):
                    retained_evidence = {key: evidence for key, evidence in inventory_evidence.items()
                        if key in inventory_features and isinstance(evidence, dict) and evidence}
                    features.update({key: inventory_features[key] for key in retained_evidence})
            stored = (
                self.specification_store.lookup(component, identifiers)
                if self.specification_store is not None
                and has_exact_identity(identifiers)
                else None
            )
            if stored:
                status["api_calls"]["local_specification_hits"] += 1
                features = {**features, **stored["features"]}
                retained_evidence.update(stored.get("evidence") or {})
            verified_evidence = _verified_intel_10105f_socket(
                component, matched.get("name") if matched else None,
                match.get("status"), features,
            )
            minimum_status = self._minimum_status(
                component, features, plan["request"]["minimums"]
            )
            if minimum_status == "BELOW_MINIMUM":
                return False
            local_id = listing.get("inventory_candidate_id")
            identity = (
                hashlib.sha256(
                    f"local-inventory:{component}:{local_id}".encode()
                ).hexdigest()[:20]
                if local_fallback and isinstance(local_id, str)
                else local_id
                if getattr(self.search, "provider_mode", "custom") == "local"
                and isinstance(local_id, str)
                and (component, local_id) in candidates
                else _candidate_identity(component, listing, identifiers)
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
                    "compatibility_evidence": {**retained_evidence, **verified_evidence},
                    "missing_compatibility_fields": [],
                    "minimum_requirement_status": minimum_status,
                    "predictions": {},
                    "dependency_targets": [],
                    "offers": [],
                },
            )
            if local_fallback or getattr(self.search, "provider_mode", "custom") == "local":
                record["sanitization_issues"] = list(record.get("sanitization_issues") or []) + list(listing.get("inventory_sanitization_issues") or [])
            sanitized = sanitize_candidate_snapshot(record, self.specification_store)
            record.update(features=sanitized["features"], compatibility_evidence=sanitized["compatibility_evidence"],
                sanitization_issues=sanitized["sanitization_issues"])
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
                if local_fallback:
                    listing = {**listing, "candidate_source": "local_inventory"}
                # Inventory specifications belong to the candidate, not every
                # repeated merchant offer in the saved snapshot.
                record["offers"].append({key: value for key, value in listing.items()
                    if key not in {"inventory_features", "inventory_evidence"}})
                return True
            return False

        for index, item_plan in enumerate(plan["searches"], start=1):
            publish_activity(
                "search",
                f"Searching {item_plan['component']} listings",
                component=item_plan["component"],
                query=item_plan["query"],
            )
            try:
                response = self._operation("searching", self.search.search,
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
                publish_activity(
                    "search_complete",
                    f"Received {len(response['results'])} {item_plan['component']} listings",
                    component=item_plan["component"],
                    query=item_plan["query"],
                    result_count=len(response["results"]),
                )
            except SearchError as exc:
                publish_activity("error", f"Could not complete the {item_plan['component']} listing search", component=item_plan["component"], query=item_plan["query"])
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
            status["stage_progress"] = {
                "completed": index,
                "total": len(plan["searches"]),
                "label": "Searching component listings",
            }
            status["api_calls"]["completed_search_requests"] = index
            status["errors"] = errors
            self.store.write_status(pool_id, status)

        # Live Shopping often lacks detailed specs or trusted currency. Reuse
        # bounded, previously saved offers as a separately marked source;
        # never relabel their price timestamp, currency or stock as current.
        if self.local_inventory is not None and not plan.get("refresh_only"):
            local_summary = {"lookups": 0, "offers_added": 0, "by_component": {}}
            for component in target_components:
                rows = [
                    item for item in plan["searches"] if item["component"] == component
                ]
                if not rows:
                    continue
                local_plan = {
                    **rows[0],
                    "min_price": min(row["min_price"] for row in rows),
                    "max_price": max(row["max_price"] for row in rows),
                }
                try:
                    local_search = getattr(
                        self.local_inventory, "fallback_search", self.local_inventory.search
                    )
                    result = self._operation("catalog_lookup", local_search,
                        local_plan["query"],
                        component,
                        plan["request"]["country"],
                        20,
                        location=plan["request"].get("location"),
                        min_price=local_plan["min_price"],
                        max_price=local_plan["max_price"],
                        sort_by=1,
                    )
                    local_summary["lookups"] += 1
                    added = 0
                    for listing in result.get("results", []):
                        # Require a stored spec record, even if it remains partial.
                        ids = extract_identifiers(listing)
                        if not self.specification_store or not self.specification_store.lookup(
                            component, ids
                        ):
                            continue
                        added += int(
                            retain_listing(local_plan, listing, local_fallback=True)
                        )
                    local_summary["by_component"][component] = added
                    local_summary["offers_added"] += added
                except SearchError as exc:
                    record_error(
                        {
                            "component": component,
                            "stage": "local_inventory",
                            "code": exc.code,
                            "message": str(exc),
                        }
                    )
            status["local_inventory"] = local_summary
            status["errors"] = errors
            self.store.write_status(pool_id, status)

        if plan.get("fallback_search_calls") and not plan.get("refresh_only"):
            present = {component for component, _identity in candidates}
            for component in target_components:
                if component in present:
                    continue
                component_plans = [
                    row for row in plan["searches"] if row["component"] == component
                ]
                if not component_plans:
                    continue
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
                publish_activity("search", f"Searching more {component} listings", component=component, query=fallback_plan["query"])
                try:
                    response = self._operation("searching", self.search.search,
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
                if not component_plans:
                    continue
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
            publish_activity("search", f"Searching {dependency_plan['component']} for the selected CPU", component=dependency_plan["component"], query=dependency_plan["query"])
            try:
                response = self._operation("searching", self.search.search,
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
                publish_activity("error", f"Could not complete the {dependency_plan['component']} listing search", component=dependency_plan["component"], query=dependency_plan["query"])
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
        page_urls_attempted = set()
        retained_candidates = []
        # Spend the limited detail lookups on dependency-targeted boards/coolers
        # first. Broad discovery candidates remain available afterwards.
        ordered_candidates = sorted(
            candidates.values(),
            key=lambda row: (
                focus_order.get(row.get("id"), len(focus_order)) if plan.get("refresh_only") and focus_ids is not None else 0,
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
        discovered_candidates = {}
        status["phase"] = "enriching"
        status["stage"] = "specifications"
        status["stage_progress"] = {
            "completed": 0,
            "total": len(ordered_candidates),
            "label": "Checking cached and product-page specifications",
        }
        self.store.write_status(pool_id, status)
        for candidate_index, candidate in enumerate(ordered_candidates, start=1):
            status["stage_progress"] = {
                "completed": candidate_index - 1,
                "total": len(ordered_candidates),
                "label": "Checking cached and product-page specifications",
            }
            self._checkpoint("checking_specifications")
            if (
                plan.get("refresh_only")
                and focus_ids is not None
                and candidate.get("id") not in focus_ids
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
            corrected = self._manufacturer_cpu_fields(candidate)
            candidate.update(features=corrected["features"], compatibility_evidence=corrected.get("compatibility_evidence", {}))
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
                **(candidate.get("compatibility_evidence") or {}),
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
                publish_activity(
                    "product_detail",
                    f"Opening a product detail page for {candidate['name']}",
                    component=component,
                    url=token_offer.get("url"),
                )
                try:
                    detail = self._operation("product_details", self.search.product_details,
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
            candidate_scrape_urls = list(dict.fromkeys(focus_source_urls.get(candidate.get("id"), [])
                + ([scrape_url] if scrape_url else [])
                + ([candidate["discovered_product_url"]] if safe_url(candidate.get("discovered_product_url")) else [])))
            scrape_url = candidate_scrape_urls[0] if candidate_scrape_urls else None
            is_refresh_target = not plan.get("refresh_only") or (
                component in target_components
                and (focus_ids is None or candidate["id"] in focus_ids)
            )
            requested_fields = focus_fields.get(candidate.get("id"), [])
            if requested_fields:
                outstanding = unresolved_fields({**candidate, "features": enrichment["features"],
                    "compatibility_evidence": combined_evidence}, requested_fields)
                status["field_repair"].setdefault("unresolved_fields", {})[candidate["id"]] = outstanding
                is_refresh_target = is_refresh_target and bool(outstanding)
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
                for source_url in candidate_scrape_urls:
                    if scrape_counts[component] >= SCRAPE_LIMIT_PER_COMPONENT:
                        break
                    scrape_url = source_url
                    page_urls_attempted.add(scrape_url)
                    scrape_counts[component] += 1
                    status["scraper"]["attempts"] += 1
                    page_checked = False
                    publish_activity(
                        "specification_page",
                        f"Reading specifications from {urlparse(scrape_url).netloc or scrape_url}",
                        component=component,
                        url=scrape_url,
                    )
                    try:
                        before = set(enrichment["features"])
                        scraped = self._operation("product_page", self.specification_scraper.scrape,
                            component,
                            scrape_url,
                            candidate.get("identifiers", {}),
                            enrichment["features"],
                            known_model=candidate["name"]
                            if candidate.get("reference_match_status") == "REVIEW_REFERENCE"
                            else None,
                            force_refresh=bool(plan.get("refresh_only") and (not focus_fields or int(plan.get("repair_round", 0)) > 0)),
                            allow_commercial=plan.get("allow_commercial_scraping", True),
                        )
                        page_checked = True
                        enrichment = scraped
                        combined_evidence.update(scraped["evidence"])
                        candidate["identifiers"] = scraped["identifiers"]
                        status["scraper"]["successes"] += 1
                        status["scraper"]["cache_hits"] += int(scraped["cached"])
                        status["scraper"]["fields_added"] += len(
                            set(scraped["features"]) - before
                        )
                        publish_activity(
                            "specification_complete",
                            f"Added {len(set(scraped['features']) - before)} specification fields",
                            component=component,
                            url=scrape_url,
                            fields_added=len(set(scraped["features"]) - before),
                            fields=list(set(scraped["features"]) - before),
                        )
                        update = scraped.get("offer_update")
                        price_applied = False
                        if (update and isinstance(update.get("price"), (int, float))
                                and not isinstance(update["price"], bool)
                                and math.isfinite(update["price"]) and update["price"] > 0
                                and update.get("currency") == plan["request"]["currency"]):
                            for offer in candidate["offers"]:
                                if (
                                    offer.get("url") == scrape_url
                                    and offer.get("currency") == update["currency"]
                                ):
                                    offer.update(update)
                                    offer["currency_source"] = "identity_verified_product_page"
                                    offer["price_observed_at"] = scraped["retrieved_at"]
                                    offer["price_source"] = "identity_verified_product_page"
                                    offer["identity_verified"] = True
                                    status["scraper"]["price_updates"] = (
                                        status["scraper"].get("price_updates", 0) + 1
                                    )
                                    price_applied = True
                        if plan.get("refresh_only"):
                            complete_offer = price_applied and update.get(
                                "availability"
                            ) in {"in_stock", "out_of_stock", "discontinued"}
                            outstanding = unresolved_fields({**candidate, "features": enrichment["features"],
                                "compatibility_evidence": combined_evidence}, requested_fields) if requested_fields else []
                            status["refresh_report"].append(
                                {
                                    "component": component,
                                    "candidate": candidate["name"],
                                    "status": "REQUESTED_FIELDS_UPDATED" if requested_fields and not outstanding else "FIELDS_STILL_UNVERIFIED" if requested_fields else "CHECKED"
                                    if complete_offer
                                    else "STOCK_UNKNOWN"
                                    if price_applied
                                    else "PRICE_NOT_AVAILABLE",
                                    "message": "The requested specification fields were verified from a matching product source." if requested_fields and not outstanding else f"These requested fields remain unverified: {', '.join(outstanding)}." if requested_fields else "Product identity, price and stock were checked."
                                    if complete_offer
                                    else "Price was checked, but stock is unknown."
                                    if price_applied
                                    else "The page did not expose a matching unambiguous price in the expected currency; verify it manually.",
                                }
                            )
                    except SpecificationScrapeError as exc:
                        publish_activity("error", f"Could not read the {component} product page", component=component, url=scrape_url)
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
                    if page_checked and (not requested_fields or not unresolved_fields({**candidate,
                            "features": enrichment["features"], "compatibility_evidence": combined_evidence}, requested_fields)):
                        break
            if requested_fields:
                outstanding = unresolved_fields({**candidate, "features": enrichment["features"],
                    "compatibility_evidence": combined_evidence}, requested_fields)
                status["field_repair"].setdefault("unresolved_fields", {})[candidate["id"]] = outstanding
                is_refresh_target = is_refresh_target and bool(outstanding)
            discovery_target = candidate["id"] if focus_fields else component
            if (plan.get("refresh_only") and plan.get("commercial_fallback") and is_refresh_target
                    and requested_fields and discover_retailer_pages(candidate, requested_fields)):
                commercial_searched_components.add(discovery_target)
                is_refresh_target = False
            if (
                plan.get("refresh_only")
                and plan.get("commercial_fallback")
                and self.commercial_search is not None
                and hasattr(self.commercial_search, "discover")
                and is_refresh_target
                and discovery_target not in commercial_searched_components
                and (requested_fields or _needs_commercial_refresh(candidate, enrichment))
            ):
                commercial_searched_components.add(discovery_target)
                discover_products(candidate)
            if (
                plan.get("refresh_only")
                and plan.get("commercial_fallback")
                and self.commercial_search is not None
                and not hasattr(self.commercial_search, "discover")
                and is_refresh_target
                and discovery_target not in commercial_searched_components
                and (requested_fields or _needs_commercial_refresh(candidate, enrichment))
                and status["commercial_fallback"]["requests"]
                < status["commercial_fallback"]["max_requests"]
            ):
                commercial_searched_components.add(discovery_target)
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
            verified_evidence = _verified_intel_10105f_socket(
                component, candidate.get("name"),
                candidate.get("reference_match_status"), enrichment["features"],
            )
            if verified_evidence:
                combined_evidence.update(verified_evidence)
                enrichment["missing_fields"] = [
                    field for field in enrichment["missing_fields"] if field != "socket"
                ]
            candidate["features"] = self._model_features(
                component,
                enrichment["features"],
                candidate.get("identifiers"),
                candidate.get("name"),
            )
            candidate["specification_status"] = enrichment["status"]
            candidate["compatibility_evidence"] = combined_evidence
            corrected = self._manufacturer_cpu_fields(candidate)
            corrected = sanitize_candidate_snapshot(corrected, self.specification_store)
            candidate.update(features=corrected["features"], compatibility_evidence=corrected["compatibility_evidence"],
                sanitization_issues=corrected["sanitization_issues"])
            enrichment["features"] = candidate["features"]
            combined_evidence = candidate["compatibility_evidence"]
            candidate["missing_compatibility_fields"] = [field for field in REQUIRED_FIELDS.get(component, ()) if field not in candidate["features"]]
            candidate["specification_status"] = "SOURCE_CONFIRMED" if not candidate["missing_compatibility_fields"] else "PARTIAL_SPECIFICATIONS"
            candidate["minimum_requirement_status"] = self._minimum_status(
                component, candidate["features"], plan["request"]["minimums"]
            )
            identity_conflict = False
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
                    try:
                        saved = self.specification_store.upsert(
                            component,
                            candidate["identifiers"],
                            source_features,
                            source_evidence,
                            source_type=source_type,
                            source_url=source_url,
                            status=enrichment["status"],
                        )
                    except SpecificationIdentityConflict:
                        # Do not retain a possibly mixed product in either the
                        # final pool or a partial pool saved after interruption.
                        identity_conflict = True
                        self._partial_candidates.pop((component, candidate.get("id")), None)
                        record_error({
                            "component": component,
                            "stage": "specification_catalog",
                            "code": "SPECIFICATION_IDENTITY_CONFLICT",
                            "message": "Conflicting product identifiers require manual review; this candidate was excluded.",
                        })
                        status["errors"] = errors
                        self.store.write_status(pool_id, status)
                        break
                    candidate["local_specification_id"] = saved["spec_id"]
                    status["api_calls"]["local_specification_writes"] += 1
            if identity_conflict:
                continue
            if candidate["minimum_requirement_status"] == "BELOW_MINIMUM":
                continue
            if candidate["features"]:
                candidate["predictions"] = self._prediction(
                    candidate["component"], candidate["features"]
                )
            retained_candidates.append(candidate)
            status["stage_progress"] = {
                "completed": candidate_index,
                "total": len(ordered_candidates),
                "label": "Checking cached and product-page specifications",
            }
            self.store.write_status(pool_id, status)

        terminal_key_error = any(row.get("code") in {"SEARCH_AUTHENTICATION_FAILED", "SEARCH_QUOTA_EXCEEDED"} for row in errors)
        if plan.get("automatic_enrichment") and terminal_key_error:
            status["automatic_enrichment"] = {"skipped": True,
                "reason": "The selected provider rejected authentication or quota; no additional paid fallback was attempted."}
        if (plan.get("automatic_enrichment") and not terminal_key_error and not plan.get("refresh_only")
                and plan.get("commercial_fallback") and self.commercial_search is not None
                and hasattr(self.commercial_search, "discover")):
            from Implementation.src.optimizer.nsga2_optimizer import candidate_readiness_report
            self._checkpoint("automatic_enrichment")
            readiness = candidate_readiness_report({"request": plan["request"], "candidates": retained_candidates})
            status["automatic_enrichment"] = {"target_components": readiness["missing_components"],
                "max_new_provider_calls": status["commercial_fallback"]["max_requests"],
                "max_leads_per_component": 3}
            self.store.write_status(pool_id, status)
            for component in readiness["missing_components"]:
                self._checkpoint("automatic_enrichment")
                if ((self._enrichment_budget is not None and self._enrichment_used() >= self._enrichment_budget)
                        or status["commercial_fallback"].get("new_calls", 0) >= status["commercial_fallback"]["max_requests"]
                        or getattr(self.commercial_search, "provider_blocked", False)):
                    break
                seeds = [row for row in retained_candidates if row.get("component") == component]
                seeds.sort(key=lambda row: (not has_exact_identity(row.get("identifiers", {})),
                    -len(row.get("features") or {}), row.get("name", "")))
                seed = seeds[0] if seeds else {"id": f"discovery:{component}", "component": component,
                    "name": FALLBACK_QUERIES[component], "identifiers": {}, "features": {}, "offers": [], "predictions": {}}
                discover_products(seed, automatic=True)

            def promise(row):
                scores = (row.get("predictions") or {}).get("component_scores") or {}
                profile = plan["request"]["profile"]
                key = "CPU_render" if row.get("component") == "CPU" and profile == "cpu_render" else "CPU" if row.get("component") == "CPU" else "GPU_render" if profile == "gpu_render" else "GPU_compute"
                value = scores.get(key)
                return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else 0

            quality_rows = [row for row in plan.get("quality_searches", [])
                if isinstance(row, dict) and row.get("component") in {"CPU", "GPU"}]
            status["automatic_enrichment"]["quality_searches"] = []
            for quality_plan in quality_rows[:2]:
                if ((self._enrichment_budget is not None and self._enrichment_used() >= self._enrichment_budget)
                        or getattr(self.commercial_search, "provider_blocked", False)):
                    break
                component = quality_plan["component"]
                options = [row for row in retained_candidates + list(discovered_candidates.values()) if row.get("component") == component]
                options.sort(key=lambda row: (-promise(row), eligible(row), -len(row.get("features") or {}), row.get("name", "")))
                seed = options[0] if options else None
                floor = quality_plan.get("min_price", 0)
                prices = [offer.get("price") for offer in (seed or {}).get("offers", [])
                    if isinstance(offer.get("price"), (int, float)) and not isinstance(offer.get("price"), bool)]
                premium_seed = seed is not None and (not floor or max(prices, default=0) >= floor)
                if not premium_seed:
                    seed = {"id": f"quality:{component}", "component": component,
                        "name": str(quality_plan.get("query") or FALLBACK_QUERIES[component]),
                        "identifiers": {}, "features": {}, "offers": [], "predictions": {}}
                status["automatic_enrichment"]["quality_searches"].append({"component": component,
                    "candidate": seed["name"], "exact_candidate_query": bool(premium_seed)})
                discover_products(seed, automatic=True,
                    query_override=None if premium_seed else quality_plan.get("query"), quality=True)

        self._checkpoint("finalizing")
        records_by_id = {row["id"]: row for row in retained_candidates}
        for identity, discovered in discovered_candidates.items():
            previous = records_by_id.get(identity)
            if previous:
                current_urls = {offer.get("url") for offer in discovered["offers"]}
                discovered["offers"].extend(offer for offer in previous["offers"] if offer.get("url") not in current_urls)
            records_by_id[identity] = discovered
        records = sorted(records_by_id.values(), key=lambda row: (row["component"], row["name"]))
        if focus_fields:
            resolved_ids = status["field_repair"].get("resolved_candidates", {})
            status["field_repair"]["unresolved_fields"] = {
                identity: unresolved_fields(records_by_id.get(resolved_ids.get(identity, identity), {}), fields)
                for identity, fields in focus_fields.items()}
        from Implementation.src.optimizer.nsga2_optimizer import candidate_readiness_report
        readiness = candidate_readiness_report({"request": plan["request"], "candidates": records})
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
                "collection": {"provider_name": plan.get("provider_name"),
                               "provider_mode": plan.get("provider_mode"),
                               "dynamic_online_search": bool(plan.get("dynamic_online_search")),
                               "include_saved_offers": bool(plan.get("include_saved_offers"))},
                "created_at": status["created_at"],
                "completed_at": datetime.now(UTC).isoformat(),
                "candidates": records,
                "candidate_counts": counts,
                "ready_for_ea": readiness["ready"],
                "blocking_requirements": [
                    "Resolve candidates whose compatibility specifications remain UNKNOWN.",
                    "Run the NSGA-II optimization endpoint; only COMPATIBLE combinations can become recommendations.",
                ],
            },
        )
        status.update(
            {
                "status": "PARTIAL" if errors or any(not counts[c] for c in plan.get("target_components", REQUIRED_COMPONENTS)) else "COLLECTED",
                "errors": errors,
                "completed_at": datetime.now(UTC).isoformat(),
                "candidate_counts": counts,
                "candidate_total": len(records),
                "compatibility_enrichment_required": missing_compatibility,
                "ready_for_ea": readiness["ready"],
                "ea_readiness": readiness,
                "phase": "completed",
                "stage": "complete",
                "stage_progress": {
                    "completed": 1,
                    "total": 1,
                    "label": "Candidate collection complete",
                },
                "retryable": bool(errors or not readiness["ready"]),
                "next_step": (
                    "Run NSGA-II to check recorded constraints; review any remaining "
                    "unknown prices, stock, BIOS, and physical clearances."
                ),
            }
        )
        self.store.write_status(pool_id, status)
