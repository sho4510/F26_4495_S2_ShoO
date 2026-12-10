"""Local JSON API for shopping search, reference specifications and CatBoost scores.

Run: python -m uvicorn Implementation.src.api.prediction_model_api:app
"""

from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from Implementation.src.api.local_candidate_client import LocalCandidateClient
from Implementation.src.api.job_registry import JobRegistry, now
from Implementation.src.api.recommendation_workflow import RecommendationWorkflow, ACTIVE_WORKFLOW_STATES, refinement_focus
from Implementation.src.api.searchapi_client import SearchAPIClient, SearchError
from Implementation.src.api.scraperapi_shopping_client import ScraperAPIShoppingClient
from Implementation.src.api.scraperapi_amazon_client import ScraperAPIAmazonClient
from Implementation.src.api.scraperapi_amazon_refresh import ScraperAPIAmazonRefreshClient
from Implementation.src.candidates.candidate_pool import (
    FALLBACK_QUERIES,
    MAX_COMMERCIAL_REFRESH_REQUESTS,
    CandidatePoolBuilder,
    CandidatePoolStore,
    create_search_plan,
)
from Implementation.src.candidates.job_control import JobControl
from Implementation.src.catalog.feature_catalog import FeatureCatalog
from Implementation.src.catalog.specification_scraper import SpecificationScraper
from Implementation.src.catalog.specification_store import SpecificationStore
from Implementation.src.compatibility.validator import REQUIRED_PARTS, validate_build
from Implementation.src.optimizer.nsga2_optimizer import (
    PoolOptimizationRunner,
    candidate_readiness_report,
)
from Implementation.src.runtime.model_inference import (
    DEFAULT_BUNDLE,
    DEFAULT_PREPARED,
    IMPLEMENTATION,
    ComponentPredictor,
)
from Implementation.src.scorer.component_scoring import PROFILES

Component = Literal["CPU", "GPU", "RAM", "SSD", "HDD"]
CatalogComponent = Literal[
    "CPU", "GPU", "Motherboard", "RAM", "SSD", "PSU", "Case", "Cooler"
]
Country = Literal["ca", "us", "jp"]


class Capacities(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    ram_gb: float | None = Field(default=None, ge=0, le=1_000_000)
    vram_gb: float | None = Field(default=None, ge=0, le=1_000_000)
    storage_gb: float | None = Field(default=None, ge=0, le=1_000_000_000)


class Compatibility(BaseModel):
    model_config = ConfigDict(extra="forbid")
    socket: StrictBool | None = None
    memory: StrictBool | None = None
    pcie: StrictBool | None = None
    case_fit: StrictBool | None = None
    psu: StrictBool | None = None
    cooling: StrictBool | None = None


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    title: str = Field(default="Manual specifications", max_length=500)
    price: float | None = Field(default=None, ge=0, le=1_000_000_000)
    currency: Literal["CAD", "USD", "JPY"] | None = None
    url: str | None = Field(default=None, max_length=4096)
    merchant: str | None = Field(default=None, max_length=150)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    profile: str = "balanced_compute"
    description: str | None = Field(default=None, max_length=1000)
    features: dict[Component, dict[str, float | str | None]] = Field(
        default_factory=dict
    )
    conditions: dict[str, dict[str, str]] = Field(default_factory=dict)
    available: Capacities = Field(default_factory=Capacities)
    required: Capacities = Field(default_factory=Capacities)
    compatibility: Compatibility = Field(default_factory=Compatibility)
    selections: dict[Component, Selection] = Field(default_factory=dict)
    example_only: bool = False

    @field_validator("profile")
    @classmethod
    def known_profile(cls, value):
        if value not in PROFILES:
            raise ValueError("Choose a supported workload profile")
        return value

    @field_validator("features", mode="before")
    @classmethod
    def finite_features(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Features must be grouped by component")  # noqa: TRY004 - Pydantic validators require ValueError for a 422 response.
        for fields in value.values():
            if not isinstance(fields, dict) or len(fields) > 40:
                raise ValueError("At most 40 scalar features per component")
            for key, item in fields.items():
                if (
                    len(key) > 80
                    or isinstance(item, bool)
                    or not isinstance(item, (int, float, str, type(None)))
                ):
                    raise ValueError("Features must be numbers, text, or null")
                if isinstance(item, (int, float)) and (
                    not math.isfinite(item) or item < 0 or item > 1e12
                ):
                    raise ValueError("Numeric features must be finite and nonnegative")
                if isinstance(item, str) and len(item) > 160:
                    raise ValueError("Feature text is too long")
        return value

    @field_validator("conditions")
    @classmethod
    def benchmark_conditions(cls, value):
        if len(value) > 10 or any(
            set(row) - {"context", "os"} or any(len(v) > 512 for v in row.values())
            for row in value.values()
        ):
            raise ValueError("Conditions may contain only benchmark context and OS")
        return value


class PoolMinimums(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    ram_gb: float = Field(default=16, ge=0, le=1_000_000)
    vram_gb: float = Field(default=0, ge=0, le=1_000_000)
    storage_gb: float = Field(default=500, ge=0, le=1_000_000_000)


class CandidatePoolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    budget: float = Field(gt=0, le=1_000_000_000)
    country: Country | None = None
    location: str | None = Field(default=None, min_length=2, max_length=160)
    profile: str | None = None
    condition: Literal["new", "refurbished", "any"] | None = None
    compatibility_policy: Literal["exploratory", "strict"] = "exploratory"
    minimums: PoolMinimums = Field(default_factory=PoolMinimums)

    @field_validator("profile")
    @classmethod
    def supported_profile(cls, value):
        if value is not None and value not in PROFILES:
            raise ValueError("Choose a supported workload profile")
        return value


class CompatibilityBuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    parts: dict[str, dict] = Field(default_factory=dict)
    estimated_system_power_w: float | None = Field(default=None, gt=0, le=100_000)
    compatibility_policy: Literal["exploratory", "strict"] = "strict"

    @field_validator("parts")
    @classmethod
    def bounded_parts(cls, value):
        unknown = set(value) - set(REQUIRED_PARTS)
        if unknown:
            raise ValueError(
                f"Unsupported component names: {', '.join(sorted(unknown))}"
            )
        if len(value) > len(REQUIRED_PARTS) or any(
            not isinstance(fields, dict) or len(fields) > 40
            for fields in value.values()
        ):
            raise ValueError(
                "Compatibility parts must contain bounded specification maps"
            )
        return value


class OptimizationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    population_size: int = Field(default=96, ge=16, le=256)
    generations: int = Field(default=60, ge=5, le=200)
    seed: int = Field(default=20261105, ge=0, le=2**32 - 1)
    max_results: int = Field(default=6, ge=1, le=50)
    compatibility_policy: Literal["exploratory", "strict"] | None = None
    refine_missing: StrictBool = True
    max_refinement_rounds: int = Field(default=2, ge=0, le=2)

    @model_validator(mode="after")
    def bounded_work(self):
        if self.population_size * self.generations > 25_000:
            raise ValueError("population_size × generations must not exceed 25,000")
        return self


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    build_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{20}$")
    allow_commercial: StrictBool = True


class CancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    phase: Literal["collection", "optimization"] = "collection"


def create_app(
    predictor: ComponentPredictor | None = None,
    search: object | None = None,
    catalog: FeatureCatalog | None = None,
    pool_root: Path | None = None,
    specification_db: Path | None = None,
    specification_scraper: SpecificationScraper | None = None,
    commercial_search: object | None = None,
) -> FastAPI:
    load_dotenv(IMPLEMENTATION.parent / ".env", override=False)

    def env_flag(name: str, default: bool = False) -> bool:
        value = os.getenv(name)
        return default if value is None else value.strip().casefold() in {"1", "true", "yes", "on"}

    # A live provider should produce this run's online listings.  Saved offers
    # are an explicit offline/hybrid option, not an invisible fallback.
    include_saved_offers = env_flag("CANDIDATE_INCLUDE_SAVED_OFFERS", False)
    live_search = env_flag("CANDIDATE_LIVE_SEARCH", True)

    @asynccontextmanager
    async def lifespan(application):
        application.state.jobs.recover_interrupted()
        if application.state.predictor is None:
            try:
                application.state.predictor = ComponentPredictor(
                    Path(os.getenv("MODEL_BUNDLE", str(DEFAULT_BUNDLE)))
                )
                application.state.catalog = application.state.catalog or FeatureCatalog(
                    DEFAULT_PREPARED
                )
            except (OSError, ValueError, KeyError):
                application.state.model_error = (
                    "Trained model artifacts or reference data are unavailable."
                )
        yield

    application = FastAPI(
        title="Partscope component performance API", version="1.0", lifespan=lifespan
    )
    application.state.predictor = predictor
    application.state.catalog = catalog
    application.state.model_error = None
    resolved_pool_root = pool_root or IMPLEMENTATION / "data/candidate_pools"
    provider_mode = os.getenv("CANDIDATE_PROVIDER", "local").strip().casefold()
    if search is not None:
        application.state.search = search
    elif provider_mode == "searchapi":
        application.state.search = SearchAPIClient(
            cache_dir=IMPLEMENTATION / "data/cache/shopping"
        )
    elif provider_mode == "scraperapi":
        application.state.search = ScraperAPIShoppingClient(
            cache_dir=IMPLEMENTATION / "data/cache/scraperapi_shopping",
            cache_seconds=0 if live_search else 900,
        )
    elif provider_mode == "scraperapi_amazon":
        application.state.search = ScraperAPIAmazonClient(
            cache_dir=IMPLEMENTATION / "data/cache/scraperapi_amazon"
        )
    else:
        application.state.search = LocalCandidateClient(resolved_pool_root)
    application.state.pool_store = CandidatePoolStore(resolved_pool_root)
    application.state.jobs = JobRegistry(application.state.pool_store)
    resolved_specification_db = specification_db or (
        pool_root.parent / "catalog/component_specs.sqlite3"
        if pool_root is not None
        else IMPLEMENTATION / "data/catalog/component_specs.sqlite3"
    )
    database_url = os.getenv("SPECIFICATION_DATABASE_URL", "").strip()
    if database_url and specification_db is None and pool_root is None:
        from Implementation.src.catalog.postgres_specification_store import PostgresSpecificationStore
        from Implementation.src.catalog.specification_bootstrap import bootstrap_catalog

        try:
            application.state.specification_store = PostgresSpecificationStore(database_url)
            application.state.specification_bootstrap = bootstrap_catalog(database_url, resolved_specification_db)
        except Exception as exc:
            # Do not silently fall back to ephemeral SQLite, or expose database
            # connection strings and credentials in startup errors.
            raise RuntimeError(f"Persistent specification catalog initialization failed ({type(exc).__name__})") from None
    else:
        application.state.specification_store = SpecificationStore(resolved_specification_db)
        application.state.specification_bootstrap = {}
    if isinstance(application.state.search, LocalCandidateClient):
        application.state.search.specification_store = (
            application.state.specification_store
        )
    application.state.local_inventory = LocalCandidateClient(
        resolved_pool_root, specification_store=application.state.specification_store
    )
    application.state.specification_scraper = (
        specification_scraper
        or SpecificationScraper(
            IMPLEMENTATION / "data/cache/specifications",
            enable_scraperapi=provider_mode != "searchapi",
        )
    )
    application.state.commercial_search = (
        commercial_search
        if commercial_search is not None
        else application.state.search
        if isinstance(application.state.search, SearchAPIClient)
        else SearchAPIClient(
            api_key="" if provider_mode in {"scraperapi", "scraperapi_amazon"} else None,
            cache_dir=IMPLEMENTATION / "data/cache/shopping",
        )
    )
    application.state.scraperapi_refresh = ScraperAPIAmazonRefreshClient(
        api_key="" if provider_mode == "searchapi" else None,
        cache_dir=IMPLEMENTATION / "data/cache/scraperapi_refresh"
    )

    def job_search_client(provider):
        # Each job has its own locked request budget and shares the disk cache.
        if type(provider) not in (ScraperAPIShoppingClient, ScraperAPIAmazonClient, ScraperAPIAmazonRefreshClient):
            return provider
        options = dict(api_key=provider._api_key, cache_dir=provider.cache_dir, transport=provider.transport)
        if type(provider) is not ScraperAPIAmazonRefreshClient:
            options["cache_seconds"] = provider.cache_seconds
        fresh = type(provider)(**options)
        fresh.cache_seconds = provider.cache_seconds
        fresh.request_limit = provider.request_limit
        fresh.max_credits = provider.max_credits
        if type(provider) is ScraperAPIShoppingClient and live_search:
            fresh.cache_seconds = 0
        return fresh

    def job_specification_scraper():
        scraper = application.state.specification_scraper
        if type(scraper) is not SpecificationScraper:
            return scraper
        fresh = SpecificationScraper(
            scraper.cache_dir, transport=scraper.transport,
            cache_seconds=scraper.cache_seconds,
            enable_scraperapi=bool(scraper.scraperapi_key),
        )
        fresh.scraperapi_key = scraper.scraperapi_key
        fresh.scraperapi_limit = min(10, scraper.scraperapi_limit)
        return fresh

    def provider_blocked_for_new_job() -> bool:
        provider = application.state.search
        if type(provider) in (ScraperAPIShoppingClient, ScraperAPIAmazonClient):
            return False
        return getattr(provider, "provider_blocked", False)

    def commercial_recollection_available() -> bool:
        return bool(
            provider_mode not in {"scraperapi", "scraperapi_amazon"}
            and application.state.commercial_search.configured
            and not getattr(application.state.commercial_search, "provider_blocked", False)
        )

    def register_job(pool_id: str, stage: str = "collection"):
        application.state.jobs.register(pool_id, stage)
        return JobControl(application.state.pool_store, pool_id, stage=stage,
                          deadline_seconds=15 * 60)

    def enrichment_client(plan: dict):
        return job_search_client(application.state.scraperapi_refresh) if plan.get("automatic_enrichment") else None

    def provider_plan(request: dict, **kwargs) -> dict:
        plan = create_search_plan(request, **kwargs)
        provider = application.state.search
        mode = getattr(provider, "provider_mode", "custom")
        plan["provider_name"] = getattr(provider, "provider_name", "Custom provider")
        plan["provider_mode"] = mode
        if mode == "local":
            plan["estimated_max_provider_calls"] = 0
            plan["product_detail_calls"] = 0
            plan["call_explanation"] = (
                "The local provider filters previously saved candidate snapshots and "
                "the SQLite specification catalog. It consumes no commercial search "
                "API credits. Allowed product pages may still be read directly for "
                "missing specifications."
            )
            plan["scope_note"] = (
                "Local inventory can contain older prices and cannot discover a model "
                "that has never been saved. Recheck availability before purchase. "
                "If SEARCHAPI_KEY is configured, missing categories and manual "
                "refreshes may use a bounded commercial fallback."
            )
        elif mode in {"scraperapi", "scraperapi_amazon", "searchapi"}:
            # Search once per category; ScraperAPI budgets belong to each job.
            original = plan["searches"]
            compact = []
            for component in plan["target_components"]:
                rows = [row for row in original if row["component"] == component]
                if not rows:
                    continue
                row = dict(rows[0])
                row["min_price"] = min(item["min_price"] for item in rows)
                row["max_price"] = max(item["max_price"] for item in rows)
                if component == "RAM":
                    row["query"] = "desktop memory kit " + plan["request"]["condition"]
                compact.append(row)
            plan.update({
                "searches": compact,
                "listing_search_calls": len(compact),
                "fallback_search_calls": 0,
                "dependency_search_calls": 0,
                "skip_dependency_search": True,
                "product_detail_calls": len(compact) if mode == "searchapi" else 0,
                "detail_limit_per_component": 1 if mode == "searchapi" else 0,
                "estimated_max_provider_calls": min(
                    len(compact) * (2 if mode == "searchapi" else 1),
                    max(0, provider.request_limit - provider.request_attempts)
                    if mode == "searchapi" else provider.request_limit,
                ),
                "call_explanation": (
                    "One provider search per component, subject to the "
                    f"{'process-wide' if mode == 'searchapi' else 'per-job'} limit of {provider.request_limit} attempts and a requested max_cost of {getattr(provider, 'max_credits', 0)} credits "
                    "per request. Confirm Shopping billing in the provider dashboard. Cache hits use no new calls. "
                    "Supplementary discovery and paid page requests share the additional budget below."
                ),
                "scope_note": (
                    "Results may omit merchant product URLs, exact model identifiers, "
                    "stock, and compatibility specifications; verify these before purchase. "
                    "This provider targets the country; city or region is not applied."
                ),
            })
            if mode in {"scraperapi", "scraperapi_amazon"}:
                plan["dynamic_online_search"] = True
                plan["include_saved_offers"] = include_saved_offers
                if live_search:
                    plan["call_explanation"] += " Each new collection bypasses the listing cache and queries the configured provider online."
                if not include_saved_offers:
                    plan["scope_note"] += " Saved local offers are not merged into this live collection; the priced candidate pool comes from this run's online listings. The local specification catalog may still supply compatibility facts."
            if mode == "searchapi":
                plan["allow_commercial_scraping"] = False
                plan["call_explanation"] = (
                    f"One SearchAPI search per component and up to one product-detail "
                    f"request per component, subject to a process-wide limit of {provider.request_limit} "
                    "new requests. Cache hits use no new calls."
                )
                plan["scope_note"] = (
                    "SearchAPI supplies listings and available details; absent specifications, "
                    "current stock, seller identity and compatibility remain unverified. "
                    "Saved offers may be included with their original price dates. "
                    "Direct pages may also be read without a commercial API."
                )
        automatic = bool(mode in {"scraperapi", "scraperapi_amazon"}
                         and application.state.scraperapi_refresh.configured)
        enrichment_limit = min(MAX_COMMERCIAL_REFRESH_REQUESTS,
            getattr(application.state.scraperapi_refresh, "request_limit", MAX_COMMERCIAL_REFRESH_REQUESTS)) if automatic else 0
        plan.update(automatic_enrichment=automatic,
            commercial_fallback=automatic, commercial_max_requests=enrichment_limit,
            listing_provider_calls_max=plan["estimated_max_provider_calls"],
            enrichment_provider_calls_max=enrichment_limit,
            product_page_reads_max=16,
            commercial_page_fallback_calls_max=min(10, getattr(application.state.specification_scraper, "scraperapi_limit", 0)))
        plan["estimated_max_provider_calls"] += enrichment_limit
        plan.update(enrichment_budget_limit=enrichment_limit,
                    enrichment_remaining=enrichment_limit, enrichment_spent_before=0)
        if automatic:
            budget = plan["request"]["budget"]
            plan["quality_searches"] = [
                {"component": component, "query": query,
                 "min_price": round(budget*low, 2), "max_price": round(budget*high, 2)}
                for component, query, low, high in (
                    ("CPU", "high performance desktop processor", .08, .30),
                    ("GPU", "high performance desktop graphics card", .25, .65))
            ]
        if automatic:
            plan["call_explanation"] += (
                f" Missing required specifications can trigger up to {enrichment_limit} additional "
                "ScraperAPI supplement requests, shared by stronger CPU/GPU discovery, "
                "specification repair and at most two post-optimization repair rounds. "
                "At most 16 direct product-page reads are planned; blocked allowed pages may use "
                f"up to {plan['commercial_page_fallback_calls_max']} ScraperAPI page requests within that same supplement budget "
                "with requested max_cost 10 each. Cache hits make no new provider request."
            )
        if not getattr(provider, "configured", True):
            plan.update(estimated_max_provider_calls=0, listing_provider_calls_max=0,
                enrichment_provider_calls_max=0, automatic_enrichment=False,
                commercial_fallback=False, commercial_max_requests=0,
                enrichment_budget_limit=0, enrichment_remaining=0,
                allow_commercial_scraping=False, commercial_page_fallback_calls_max=0)
            plan["call_explanation"] = (
                "The live provider is not configured. No online candidates can be collected; configure SCRAPERAPI_KEY before starting a live search."
            )
        plan.setdefault("dynamic_online_search", False)
        plan.setdefault("include_saved_offers", include_saved_offers if mode != "local" else True)
        return plan

    def repair_plan_for(source_pool, result, focus, remaining, used, round_number):
        plan = provider_plan(result.get("request") or source_pool["request"], base_pool_id=source_pool["pool_id"])
        configured = application.state.scraperapi_refresh.configured
        sources = {}
        for target in result.get("enrichment_targets", []):
            for part in target.get("components", []):
                sources.setdefault(part.get("candidate_id"), []).extend(part.get("source_urls", []))
        plan.update(refresh_only=True, automatic_enrichment=False, quality_searches=[],
            searches=[], listing_search_calls=0, fallback_search_calls=0,
            dependency_search_calls=0, product_detail_calls=0,
            focus_candidate_ids=list(focus), focus_fields=focus,
            focus_source_urls={key: list(dict.fromkeys(value)) for key, value in sources.items() if key},
            target_components=sorted({row["component"] for row in source_pool["candidates"] if row["id"] in focus}),
            allow_commercial_scraping=bool(configured and remaining > 0),
            commercial_fallback=bool(configured and remaining > 0),
            commercial_max_requests=remaining if configured else 0,
            enrichment_remaining=remaining if configured else 0,
            enrichment_budget_limit=used+remaining, enrichment_spent_before=used,
            estimated_max_provider_calls=remaining if configured else 0,
            refinement_round=round_number, repair_round=round_number-1,
            provider_name="Targeted specification repair", provider_mode="commercial_fallback" if configured else "local")
        return plan

    def repair_builder_for(plan, control):
        return CandidatePoolBuilder(job_search_client(application.state.search),
            application.state.catalog, application.state.predictor, application.state.pool_store,
            specification_store=application.state.specification_store,
            specification_scraper=job_specification_scraper(),
            commercial_search=job_search_client(application.state.scraperapi_refresh) if plan.get("commercial_fallback") else None,
            job_control=control)

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        # Do not echo arbitrary input objects (including non-finite numbers).
        return JSONResponse(
            {
                "detail": [
                    {
                        "loc": list(error["loc"]),
                        "msg": error["msg"],
                        "type": error["type"],
                    }
                    for error in exc.errors()
                ]
            },
            status_code=422,
        )

    @application.exception_handler(SearchError)
    async def search_error_handler(request: Request, exc: SearchError):
        return JSONResponse(
            {"error": {"code": exc.code, "message": str(exc)}},
            status_code=exc.status_code,
        )

    def model() -> ComponentPredictor:
        if application.state.predictor is None:
            raise HTTPException(
                503,
                application.state.model_error or "The prediction models are not ready.",
            )
        return application.state.predictor

    @application.get("/api/health")
    def health():
        catalog_stats = application.state.specification_store.stats()
        return {
            "status": "ok" if application.state.predictor else "degraded",
            "model_ready": application.state.predictor is not None,
            "search_configured": application.state.search.configured,
            "search_provider": getattr(
                application.state.search, "provider_name", "custom"
            ),
            "search_mode": getattr(application.state.search, "provider_mode", "custom"),
            "commercial_search_configured": commercial_recollection_available(),
            "search_provider_usage": {
                "attempts_this_process": getattr(application.state.search, "request_attempts", None),
                "max_attempts_this_process": getattr(application.state.search, "request_limit", None),
            },
            "refresh_discovery": {
                "request_limit_scope": "process" if provider_mode == "searchapi" else "job",
                "provider": getattr(application.state.commercial_search, "provider_name", "SearchAPI.io") if provider_mode == "searchapi" else application.state.scraperapi_refresh.provider_name,
                "configured": application.state.commercial_search.configured if provider_mode == "searchapi" else application.state.scraperapi_refresh.configured,
                "attempts_this_process": getattr(application.state.commercial_search, "request_attempts", 0) if provider_mode == "searchapi" else application.state.scraperapi_refresh.request_attempts,
                "max_attempts_this_process": getattr(application.state.commercial_search, "request_limit", MAX_COMMERCIAL_REFRESH_REQUESTS) if provider_mode == "searchapi" else application.state.scraperapi_refresh.request_limit,
                "requested_max_credits_per_attempt": None if provider_mode == "searchapi" else application.state.scraperapi_refresh.max_credits,
            },
            "scraperapi": {
                "configured": bool(getattr(application.state.specification_scraper, "scraperapi_key", "")),
                "attempts_this_process": getattr(application.state.specification_scraper, "scraperapi_attempts", 0),
                "max_attempts_this_process": getattr(application.state.specification_scraper, "scraperapi_limit", 0),
            },
            "model_release": application.state.predictor.bundle.name
            if application.state.predictor
            else None,
            "local_specifications": catalog_stats["records"],
            "specification_storage": "postgresql" if database_url and specification_db is None and pool_root is None else "sqlite",
            "specification_import": {
                name: {"source_records": item["source_records"], "inserted": item["inserted"],
                       "already_identical": item["already_identical"], "conflicts": len(item["conflicts"]),
                       "archived": item["archived"], "already_archived": item["already_archived"]}
                for name, item in application.state.specification_bootstrap.items()
            },
        }

    @application.get("/api/model")
    def metadata():
        return model().metadata()

    @application.get("/api/example")
    def example():
        data = model().example()
        data.pop("description", None)
        return data

    @application.get("/api/catalog")
    def reference_catalog(
        component: Component,
        q: str = Query(default="", max_length=160),
        limit: int = Query(default=12, ge=1, le=30),
    ):
        if application.state.catalog is None:
            raise HTTPException(503, "Reference specifications are unavailable.")
        return {
            "component": component,
            "source": "local_reference_candidates",
            "results": application.state.catalog.search(component, q, limit),
        }

    @application.get("/api/specifications/stats")
    def specification_stats():
        return application.state.specification_store.stats()

    @application.get("/api/specifications")
    def specification_search(
        component: CatalogComponent | None = None,
        q: str = Query(default="", max_length=160),
        limit: int = Query(default=30, ge=1, le=200),
    ):
        return {
            "source": "evidence_backed_specification_catalog",
            "results": application.state.specification_store.search(
                component, q, limit
            ),
        }

    @application.get("/api/search")
    def search_products(
        component: Component,
        q: str = Query(min_length=2, max_length=160),
        country: Country = "ca",
        limit: int = Query(default=8, ge=1, le=20),
    ):
        result = application.state.search.search(q, component, country, limit)
        if application.state.catalog:
            for item in result["results"]:
                item["specification_match"] = application.state.catalog.match(
                    component, item["title"]
                )
        return result

    @application.post("/api/candidate-pools/plan")
    def candidate_pool_plan(payload: CandidatePoolRequest):
        return provider_plan(payload.model_dump(exclude_none=True))

    @application.post("/api/candidate-pools", status_code=202)
    @application.state.jobs.idempotent("collection")
    def create_candidate_pool(
        payload: CandidatePoolRequest, background_tasks: BackgroundTasks, request: Request
    ):
        plan = provider_plan(payload.model_dump(exclude_none=True))
        status = application.state.pool_store.create(plan)
        control = register_job(status["pool_id"])
        status = application.state.pool_store.read_status(status["pool_id"])
        builder = CandidatePoolBuilder(
            job_search_client(application.state.search),
            application.state.catalog,
            application.state.predictor,
            application.state.pool_store,
            specification_store=application.state.specification_store,
            specification_scraper=job_specification_scraper(),
            commercial_search=enrichment_client(plan),
            job_control=control,
            local_inventory=application.state.local_inventory
            if include_saved_offers and getattr(application.state.search, "provider_mode", "") in {"scraperapi", "scraperapi_amazon", "searchapi"}
            else None,
        )
        background_tasks.add_task(builder.build, status["pool_id"], plan)
        return {
            **status,
            "plan": {
                "request": plan["request"],
                "listing_search_calls": plan["listing_search_calls"],
                "fallback_search_calls": plan["fallback_search_calls"],
                "dependency_search_calls": plan["dependency_search_calls"],
                "estimated_max_provider_calls": plan["estimated_max_provider_calls"],
                "product_detail_calls": plan["product_detail_calls"],
                "call_explanation": plan["call_explanation"],
                "scope_note": plan["scope_note"],
                "provider_name": plan["provider_name"],
                "provider_mode": plan["provider_mode"],
                "dynamic_online_search": plan.get("dynamic_online_search", False),
                "include_saved_offers": plan.get("include_saved_offers", False),
            },
        }

    @application.get("/api/candidate-pools/{pool_id}")
    def candidate_pool_status(pool_id: str):
        try:
            status = application.state.pool_store.read_status(pool_id)
            status.setdefault("request", application.state.jobs.request_for(pool_id))
            status.setdefault("updated_at", status.get("completed_at") or status.get("created_at"))
            status.setdefault("phase", "completed" if status.get("completed_at") else "collecting")
            status.setdefault("retryable", status.get("status") in {"FAILED", "INTERRUPTED", "PARTIAL"})
            if status.get("status") not in ("QUEUED", "COLLECTING") and (application.state.pool_store.directory(pool_id) / "pool.json").is_file():
                status["ea_readiness"] = candidate_readiness_report(
                    application.state.pool_store.read_pool(pool_id)
                )
                terminal_provider_error = any(
                    error.get("code") in {"SEARCH_AUTHENTICATION_FAILED", "SEARCH_QUOTA_EXCEEDED", "SEARCH_NOT_CONFIGURED"}
                    for error in status.get("errors", [])
                )
                status["recollection_available"] = (
                    not terminal_provider_error
                    and not status["ea_readiness"]["ready"]
                    and int(status.get("retry_round") or 0) < 2
                    and (
                        not provider_blocked_for_new_job()
                        or commercial_recollection_available()
                    )
                )
                if terminal_provider_error or (provider_blocked_for_new_job() and not commercial_recollection_available()):
                    status["recollection_unavailable_reason"] = "The selected provider has reached its request limit or is temporarily blocked. Review missing data and provider usage before retrying."
            return status
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Candidate pool was not found.") from None

    @application.post("/api/candidate-pools/{pool_id}/recollection", status_code=202)
    @application.state.jobs.idempotent("recollection")
    def recollect_missing_candidates(pool_id: str, background_tasks: BackgroundTasks, request: Request):
        try:
            previous_status = application.state.pool_store.read_status(pool_id)
            previous_pool = application.state.pool_store.read_pool(pool_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Candidate pool was not found.") from None
        if previous_status.get("status") in ("QUEUED", "COLLECTING"):
            raise HTTPException(
                409, "Candidate collection must finish before retrying."
            )
        readiness = candidate_readiness_report(previous_pool)
        if readiness["ready"]:
            raise HTTPException(409, "This candidate pool is already ready for the EA.")
        retry_round = int(previous_status.get("retry_round", 0)) + 1
        if retry_round > 2:
            raise HTTPException(
                409,
                "The automatic recollection limit was reached. Review the displayed missing specifications.",
            )
        if provider_blocked_for_new_job() and not commercial_recollection_available():
            raise HTTPException(409, "The selected provider has reached its request limit or is temporarily blocked.")
        plan = provider_plan(
            previous_pool["request"],
            components=readiness["missing_components"],
            retry_round=retry_round,
            base_pool_id=pool_id,
        )
        collection_search = job_search_client(application.state.search)
        if commercial_recollection_available():
            collection_search = application.state.commercial_search
            original_searches = plan["searches"]
            plan["searches"] = []
            for component in readiness["missing_components"]:
                bands = [
                    row for row in original_searches if row["component"] == component
                ]
                query = (
                    "desktop memory kit"
                    if component == "RAM"
                    else FALLBACK_QUERIES[component]
                )
                if plan["request"]["condition"] != "any":
                    query += " " + plan["request"]["condition"]
                plan["searches"].append(
                    {
                        "component": component,
                        "band": "missing",
                        "query": query,
                        "min_price": min(row["min_price"] for row in bands),
                        "max_price": max(row["max_price"] for row in bands),
                        "limit": 20,
                    }
                )
            count = len(plan["searches"])
            plan.update(
                {
                    "provider_name": "SearchAPI fallback",
                    "provider_mode": "commercial_fallback",
                    "listing_search_calls": count,
                    "fallback_search_calls": 0,
                    "dependency_search_calls": 0,
                    "skip_dependency_search": True,
                    "detail_limit_per_component": 1,
                    "product_detail_calls": count,
                    "estimated_max_provider_calls": 2 * count,
                }
            )
        status = application.state.pool_store.create(plan)
        control = register_job(status["pool_id"])
        status = application.state.pool_store.read_status(status["pool_id"])
        builder = CandidatePoolBuilder(
            collection_search,
            application.state.catalog,
            application.state.predictor,
            application.state.pool_store,
            specification_store=application.state.specification_store,
            specification_scraper=job_specification_scraper(),
            commercial_search=enrichment_client(plan),
            job_control=control,
        )
        background_tasks.add_task(builder.build, status["pool_id"], plan)
        return {
            **status,
            "recollection": {
                "source_pool_id": pool_id,
                "target_components": readiness["missing_components"],
                "estimated_max_provider_calls": plan["estimated_max_provider_calls"],
            },
        }

    @application.post("/api/candidate-pools/{pool_id}/refresh", status_code=202)
    @application.state.jobs.idempotent("refresh")
    def refresh_candidate_information(
        pool_id: str, payload: RefreshRequest, background_tasks: BackgroundTasks, request: Request
    ):
        try:
            previous_status = application.state.pool_store.read_status(pool_id)
            previous_pool = application.state.pool_store.read_pool(pool_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Candidate pool was not found.") from None
        if previous_status.get("status") in ("QUEUED", "COLLECTING"):
            raise HTTPException(
                409, "Candidate collection must finish before refreshing."
            )

        focus_ids = None
        selected_result = None
        if payload.build_id:
            try:
                result = application.state.pool_store.read_optimization(pool_id)
                selected_result = result
            except (FileNotFoundError, ValueError):
                raise HTTPException(404, "Recommendation was not found.") from None
            recommendation = next(
                (
                    row
                    for row in result.get("recommendations", []) + result.get("alternatives", [])
                    if row.get("build_id") == payload.build_id
                ),
                None,
            )
            if recommendation is None:
                raise HTTPException(404, "Recommendation was not found.")
            focus_ids = [
                part["id"]
                for part in recommendation.get("parts", {}).values()
                if part.get("id")
            ]
            if not focus_ids:
                raise HTTPException(
                    409, "The recommendation contains no candidate IDs to refresh."
                )

        if selected_result is None:
            try:
                selected_result = application.state.pool_store.read_optimization(pool_id)
            except (FileNotFoundError, ValueError):
                selected_result = {}
        refresh_request = dict(previous_pool["request"])
        selected_policy = selected_result.get("compatibility_policy") or selected_result.get("request", {}).get("compatibility_policy")
        if selected_policy in {"strict", "exploratory"}:
            refresh_request["compatibility_policy"] = selected_policy
        plan = provider_plan(refresh_request, base_pool_id=pool_id)
        refresh_search = (
            commercial_search
            if commercial_search is not None
            else application.state.commercial_search
            if provider_mode == "searchapi"
            else application.state.scraperapi_refresh
            if provider_mode in {"scraperapi", "scraperapi_amazon"}
            else application.state.scraperapi_refresh
            if application.state.scraperapi_refresh.configured
            else application.state.commercial_search
        )
        if provider_mode == "searchapi" and payload.allow_commercial and not refresh_search.configured:
            raise HTTPException(503, "SearchAPI refresh requires SEARCHAPI_KEY.")
        if provider_mode in {"scraperapi", "scraperapi_amazon"} and payload.allow_commercial and not refresh_search.configured:
            raise HTTPException(503, "ScraperAPI refresh requires SCRAPERAPI_KEY.")
        refresh_search = job_search_client(refresh_search)
        commercial_enabled = bool(payload.allow_commercial and refresh_search.configured)
        refresh_limit = min(MAX_COMMERCIAL_REFRESH_REQUESTS, getattr(refresh_search, "request_limit", MAX_COMMERCIAL_REFRESH_REQUESTS))
        plan.update(
            {
                "refresh_only": True,
                "automatic_enrichment": False,
                "allow_commercial_scraping": payload.allow_commercial and provider_mode != "searchapi",
                "focus_candidate_ids": focus_ids,
                "focus_fields": {identity: fields for identity, fields in refinement_focus(selected_result).items()
                    if focus_ids is None or identity in focus_ids},
                "searches": [],
                "listing_search_calls": 0,
                "fallback_search_calls": 0,
                "dependency_search_calls": 0,
                "product_detail_calls": 0,
                "estimated_max_provider_calls": refresh_limit
                if commercial_enabled
                else 0,
                "commercial_fallback": commercial_enabled,
                "commercial_max_requests": refresh_limit
                if commercial_enabled
                else 0,
                "provider_name": f"Direct pages + {getattr(refresh_search, 'provider_name', 'commercial provider')} fallback"
                if commercial_enabled
                else "Direct product-page refresh",
                "provider_mode": "commercial_fallback"
                if commercial_enabled
                else "local",
            }
        )
        status = application.state.pool_store.create(plan)
        control = register_job(status["pool_id"])
        status = application.state.pool_store.read_status(status["pool_id"])
        builder = CandidatePoolBuilder(
            job_search_client(application.state.search),
            application.state.catalog,
            application.state.predictor,
            application.state.pool_store,
            specification_store=application.state.specification_store,
            specification_scraper=job_specification_scraper(),
            commercial_search=refresh_search
            if commercial_enabled
            else None,
            job_control=control,
        )
        background_tasks.add_task(builder.build, status["pool_id"], plan)
        return {
            **status,
            "refresh": {
                "source_pool_id": pool_id,
                "build_id": payload.build_id,
                "commercial_api_calls_max": refresh_limit
                if commercial_enabled
                else 0,
                "commercial_enabled": commercial_enabled,
                "commercial_provider": getattr(refresh_search, "provider_name", "Commercial provider") if commercial_enabled else None,
            },
        }

    @application.post("/api/candidate-pools/{pool_id}/cancel")
    @application.state.jobs.idempotent("cancel")
    def cancel_candidate_job(pool_id: str, payload: CancelRequest, request: Request):
        store = application.state.pool_store
        try:
            collection = store.read_status(pool_id)
            status = collection if payload.phase == "collection" else store.read_optimization_status(pool_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "The requested job was not found.") from None
        if payload.phase == "optimization":
            workflow_path = store.directory(pool_id) / "workflow_status.json"
            if workflow_path.is_file():
                import json
                try:
                    workflow = json.loads(workflow_path.read_text())
                    if (workflow.get("created_at") == status.get("created_at")
                            and workflow.get("status") in ACTIVE_WORKFLOW_STATES):
                        status.update(status=workflow["status"], phase=workflow.get("phase"))
                except (OSError, ValueError):
                    pass
        active = {"QUEUED", "COLLECTING"} if payload.phase == "collection" else ACTIVE_WORKFLOW_STATES
        if status.get("status") not in active:
            return {"pool_id": pool_id, "phase": payload.phase,
                "status": status.get("status"), "cancel_requested": False}
        store._write(store.directory(pool_id) / f"control_{payload.phase}.json",
            {"cancel_requested": True, "reason": "The search conditions changed or cancellation was requested."})
        controlling_pool = status.get("control_pool_id", pool_id)
        if controlling_pool != pool_id:
            store._write(store.directory(controlling_pool) / "control_optimization.json",
                {"cancel_requested": True, "reason": "Cancellation requested for a refinement step."})
        status.update(cancel_requested=True, phase="cancelling", updated_at=now())
        if payload.phase == "collection":
            store.write_status(pool_id, status)
        else:
            store.write_optimization_status(pool_id, status)
        return {"pool_id": pool_id, "phase": payload.phase,
            "status": "CANCEL_REQUESTED", "cancel_requested": True,
            "message": "The current operation may finish; no further external request will start."}

    @application.post("/api/candidate-pools/{pool_id}/optimization", status_code=202)
    @application.state.jobs.idempotent("optimization")
    def start_candidate_pool_optimization(
        pool_id: str,
        payload: OptimizationRequest,
        background_tasks: BackgroundTasks,
        request: Request,
    ):
        try:
            collection = application.state.pool_store.read_status(pool_id)
            if collection.get("status") in {"QUEUED", "COLLECTING"}:
                raise HTTPException(409, "Candidate collection must finish before optimization.")
            try:
                existing = application.state.pool_store.read_optimization_status(
                    pool_id
                )
            except FileNotFoundError:
                existing = None
            workflow_path = application.state.pool_store.directory(pool_id) / "workflow_status.json"
            if workflow_path.is_file():
                import json
                try:
                    if json.loads(workflow_path.read_text()).get("status") in ACTIVE_WORKFLOW_STATES:
                        raise HTTPException(409, "This recommendation workflow is already running.")
                except (OSError, ValueError):
                    pass
            if existing and existing.get("status") in ("QUEUED", "OPTIMIZING", "REFINING"):
                raise HTTPException(409, "This candidate pool is already optimizing.")
            settings = payload.model_dump()
            status = application.state.pool_store.create_optimization(pool_id, settings)
            control = register_job(pool_id, "optimization")
            status = application.state.pool_store.read_optimization_status(pool_id)
        except ValueError:
            raise HTTPException(404, "Candidate pool was not found.") from None
        except FileNotFoundError:
            raise HTTPException(
                409, "Candidate collection must finish before optimization."
            ) from None
        supplement_limit = min(16, application.state.scraperapi_refresh.request_limit) if application.state.scraperapi_refresh.configured else 0
        workflow = RecommendationWorkflow(application.state.pool_store, application.state.jobs,
            repair_plan_for, repair_builder_for, supplement_limit=supplement_limit)
        background_tasks.add_task(
            workflow.run,
            pool_id,
            settings,
            job_control=control,
        )
        return status

    @application.get("/api/candidate-pools/{pool_id}/optimization/status")
    def candidate_pool_optimization_status(pool_id: str):
        try:
            status = application.state.pool_store.read_optimization_status(pool_id)
            workflow_path = application.state.pool_store.directory(pool_id) / "workflow_status.json"
            if workflow_path.is_file():
                import json
                try:
                    workflow = json.loads(workflow_path.read_text())
                    if (workflow.get("created_at") == status.get("created_at")
                            and workflow.get("status") in ACTIVE_WORKFLOW_STATES | {"INTERRUPTED", "CANCELLED", "FAILED"}):
                        status.update(status=workflow["status"], phase=workflow.get("phase"),
                            refinement=workflow.get("refinement"), pipeline_running=True,
                            effective_pool_id=workflow.get("effective_pool_id"))
                        if workflow["status"] == "REFINING" and workflow.get("effective_pool_id"):
                            try:
                                child_status = application.state.pool_store.read_status(workflow["effective_pool_id"])
                                status["refinement_activity"] = {
                                    key: child_status.get(key)
                                    for key in ("status", "current_activity", "activity_log")
                                }
                            except (FileNotFoundError, ValueError):
                                pass
                        if workflow["status"] not in ACTIVE_WORKFLOW_STATES:
                            status.update(message=workflow.get("message"), retryable=True,
                                result_available=workflow.get("result_available", False), pipeline_running=False)
                except (OSError, ValueError):
                    pass
            status.setdefault("request", application.state.jobs.request_for(pool_id))
            status.setdefault("updated_at", status.get("completed_at") or status.get("created_at"))
            status.setdefault("phase", "completed" if status.get("completed_at") else "optimizing")
            status.setdefault("retryable", status.get("status") in {"FAILED", "INTERRUPTED", "CANCELLED", "NO_FEASIBLE_BUILDS", "BLOCKED_MISSING_COMPONENT_CANDIDATES"})
            return status
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Optimization job was not found.") from None

    @application.get("/api/candidate-pools/{pool_id}/optimization")
    def candidate_pool_optimization_result(pool_id: str):
        try:
            return application.state.pool_store.read_optimization(pool_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Optimization result was not found.") from None

    @application.post("/api/compatibility/validate")
    def compatibility_validate(payload: CompatibilityBuildRequest):
        return validate_build(payload.model_dump(exclude_none=True, exclude={"compatibility_policy"}),
                              compatibility_policy=payload.compatibility_policy)

    @application.post("/api/predict")
    def predict(payload: PredictionRequest):
        predictor = model()
        for component, values in payload.features.items():
            unknown = set(values) - set(predictor.schema[component])
            if unknown:
                raise HTTPException(
                    422,
                    f"Unsupported feature fields for {component}: {', '.join(sorted(unknown))}",
                )
            for field, value in values.items():
                if value is None:
                    continue
                definition = predictor.schema[component][field]
                if definition["type"] == "number":
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        raise HTTPException(
                            422,
                            f"Provide a numeric value for {component} {definition['label']} ({definition['unit']}).",
                        ) from None
                    if not math.isfinite(number) or number < 0 or number > 1e12:
                        raise HTTPException(
                            422,
                            f"Invalid numeric value for {component} {definition['label']}.",
                        )
                    values[field] = number
                elif not isinstance(value, str):
                    raise HTTPException(
                        422, f"Provide text for {component} {definition['label']}."
                    )
        unknown_conditions = set(payload.conditions) - set(predictor.models)
        if unknown_conditions:
            raise HTTPException(422, "Unsupported benchmark metric in conditions")
        try:
            return predictor.evaluate(
                payload.model_dump(exclude_none=True), payload.profile
            )
        except (OSError, KeyError, ValueError):
            raise HTTPException(
                503,
                "A model artifact could not be evaluated. Check the local model release.",
            ) from None

    return application


app = create_app()
