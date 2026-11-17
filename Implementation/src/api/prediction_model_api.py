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

from Implementation.src.api.serp_api import SearchError, SerpAPIClient
from Implementation.src.candidates.candidate_pool import (
    CandidatePoolBuilder,
    CandidatePoolStore,
    create_search_plan,
)
from Implementation.src.catalog.feature_catalog import FeatureCatalog
from Implementation.src.catalog.icecat_client import IcecatClient
from Implementation.src.catalog.specification_store import SpecificationStore
from Implementation.src.compatibility.validator import REQUIRED_PARTS, validate_build
from Implementation.src.optimizer.nsga2_optimizer import PoolOptimizationRunner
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
            raise ValueError("Compatibility parts must contain bounded specification maps")
        return value


class OptimizationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    population_size: int = Field(default=96, ge=16, le=256)
    generations: int = Field(default=60, ge=5, le=200)
    seed: int = Field(default=20261105, ge=0, le=2**32 - 1)
    max_results: int = Field(default=20, ge=1, le=50)

    @model_validator(mode="after")
    def bounded_work(self):
        if self.population_size * self.generations > 25_000:
            raise ValueError("population_size × generations must not exceed 25,000")
        return self


def create_app(
    predictor: ComponentPredictor | None = None,
    search: SerpAPIClient | None = None,
    catalog: FeatureCatalog | None = None,
    pool_root: Path | None = None,
    specification_db: Path | None = None,
    icecat: IcecatClient | None = None,
) -> FastAPI:
    load_dotenv(IMPLEMENTATION.parent / ".env", override=False)

    @asynccontextmanager
    async def lifespan(application):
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
    application.state.search = search or SerpAPIClient(
        cache_dir=IMPLEMENTATION / "data/cache/shopping"
    )
    application.state.icecat = icecat or IcecatClient(
        cache_dir=IMPLEMENTATION / "data/cache/icecat"
    )
    application.state.pool_store = CandidatePoolStore(
        pool_root or IMPLEMENTATION / "data/candidate_pools"
    )
    application.state.specification_store = SpecificationStore(
        specification_db
        or (
            pool_root.parent / "catalog/component_specs.sqlite3"
            if pool_root is not None
            else IMPLEMENTATION / "data/catalog/component_specs.sqlite3"
        )
    )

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
        return {
            "status": "ok" if application.state.predictor else "degraded",
            "model_ready": application.state.predictor is not None,
            "search_configured": application.state.search.configured,
            "open_icecat_configured": application.state.icecat.configured,
            "model_release": application.state.predictor.bundle.name
            if application.state.predictor
            else None,
            "local_specifications": application.state.specification_store.stats()[
                "records"
            ],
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
            "source": "local_evidence_backed_sqlite_catalog",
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
        return create_search_plan(payload.model_dump(exclude_none=True))

    @application.post("/api/candidate-pools", status_code=202)
    def create_candidate_pool(
        payload: CandidatePoolRequest, background_tasks: BackgroundTasks
    ):
        if not application.state.search.configured:
            raise HTTPException(
                503,
                "Live candidate collection requires a configured SerpAPI key.",
            )
        plan = create_search_plan(payload.model_dump(exclude_none=True))
        status = application.state.pool_store.create(plan)
        builder = CandidatePoolBuilder(
            application.state.search,
            application.state.catalog,
            application.state.predictor,
            application.state.pool_store,
            specification_store=application.state.specification_store,
            icecat=application.state.icecat,
        )
        background_tasks.add_task(builder.build, status["pool_id"], plan)
        return {
            **status,
            "plan": {
                "request": plan["request"],
                "listing_search_calls": plan["listing_search_calls"],
                "fallback_search_calls": plan["fallback_search_calls"],
                "estimated_max_serpapi_calls": plan["estimated_max_serpapi_calls"],
                "product_detail_calls": plan["product_detail_calls"],
                "open_icecat_calls": plan["open_icecat_calls"],
                "call_explanation": plan["call_explanation"],
                "specification_call_explanation": plan[
                    "specification_call_explanation"
                ],
                "scope_note": plan["scope_note"],
            },
        }

    @application.get("/api/candidate-pools/{pool_id}")
    def candidate_pool_status(pool_id: str):
        try:
            return application.state.pool_store.read_status(pool_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Candidate pool was not found.") from None

    @application.post(
        "/api/candidate-pools/{pool_id}/optimization", status_code=202
    )
    def start_candidate_pool_optimization(
        pool_id: str,
        payload: OptimizationRequest,
        background_tasks: BackgroundTasks,
    ):
        try:
            try:
                existing = application.state.pool_store.read_optimization_status(
                    pool_id
                )
            except FileNotFoundError:
                existing = None
            if existing and existing.get("status") in ("QUEUED", "OPTIMIZING"):
                raise HTTPException(409, "This candidate pool is already optimizing.")
            settings = payload.model_dump()
            status = application.state.pool_store.create_optimization(
                pool_id, settings
            )
        except ValueError:
            raise HTTPException(404, "Candidate pool was not found.") from None
        except FileNotFoundError:
            raise HTTPException(
                409, "Candidate collection must finish before optimization."
            ) from None
        background_tasks.add_task(
            PoolOptimizationRunner(application.state.pool_store).run,
            pool_id,
            settings,
        )
        return status

    @application.get("/api/candidate-pools/{pool_id}/optimization/status")
    def candidate_pool_optimization_status(pool_id: str):
        try:
            return application.state.pool_store.read_optimization_status(pool_id)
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
        return validate_build(payload.model_dump(exclude_none=True))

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
