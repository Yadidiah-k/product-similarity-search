from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, List, Protocol, TypeVar

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from similarity.catalogue import ProductCatalogue
from similarity.config import Settings, get_settings
from similarity.search import ProductNotFoundError
from similarity.telemetry import Telemetry, build_telemetry, configure_logging, instrument_search_steps

logger = logging.getLogger("similarity.api")
FRONTEND_PAGE = Path(__file__).parent / "static" / "index.html"
Result = TypeVar("Result")


class ProductSearcher(Protocol):
    def find_similar_products(self, product_id: str, num_similar: int) -> List[str]: ...

    def explain_similar_products(self, product_id: str, num_similar: int) -> list[dict]: ...


class FeatureExplanation(BaseModel):
    score: float | None
    contribution: float | None
    imputed: bool


class SimilarProductExplanation(BaseModel):
    product_id: str
    name: str
    similarity: float
    quality_bonus: float
    final_score: float
    features: dict[str, FeatureExplanation]


class HealthStatus(BaseModel):
    status: str


class ProductSummary(BaseModel):
    product_id: str
    name: str
    brand: str | None = None
    price: float | None = None
    image_url: str | None = None
    category: str | None = None
    gender_age: str | None = None
    rating: float | None = None
    review_count: int | None = None


class ServiceOverloadedError(Exception):
    pass


class RequestTimedOutError(Exception):
    pass


class ConcurrencyLimiter:
    def __init__(self, limit: int):
        self.limit = limit
        self.active = 0
        self.lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self.lock:
            if self.active >= self.limit:
                return False
            self.active += 1
            return True

    def release(self) -> None:
        with self.lock:
            self.active -= 1


class ResultCache:
    def __init__(self, max_entries: int):
        self.max_entries = max_entries
        self.entries: OrderedDict[tuple, tuple] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: tuple) -> tuple | None:
        with self.lock:
            if key not in self.entries:
                return None
            self.entries.move_to_end(key)
            return self.entries[key]

    def put(self, key: tuple, value: tuple) -> None:
        with self.lock:
            self.entries[key] = value
            self.entries.move_to_end(key)
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)


def load_searcher_from_artifacts() -> ProductSearcher:
    from similarity.search import SimilaritySearcher

    return SimilaritySearcher.from_artifacts(get_settings())


def count_products(searcher: ProductSearcher) -> int | None:
    products = getattr(searcher, "products", None)
    return None if products is None else len(products)


def build_catalogue(searcher: ProductSearcher) -> ProductCatalogue | None:
    products = getattr(searcher, "products", None)
    if products is None or not hasattr(products, "columns") or "product_id" not in products.columns:
        return None
    return ProductCatalogue(products)


def find_route_path(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", request.url.path)


def create_app(
    load_searcher: Callable[[], ProductSearcher] = load_searcher_from_artifacts,
    settings: Settings | None = None,
    telemetry: Telemetry | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    telemetry = telemetry or build_telemetry(settings)
    service_metrics = telemetry.metrics
    limiter = ConcurrencyLimiter(settings.max_concurrent_requests)
    cache = ResultCache(settings.api_cache_size)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = time.perf_counter()
        with telemetry.tracer.start_as_current_span("index.load"):
            searcher = await run_in_threadpool(load_searcher)
            from similarity import search as search_module

            traced_steps = instrument_search_steps(searcher, search_module, telemetry.tracer)
        load_seconds = time.perf_counter() - started
        service_metrics.index_load_duration.record(load_seconds)
        products = count_products(searcher)
        if products is not None:
            service_metrics.index_products.set(products)
        app.state.catalogue = build_catalogue(searcher)
        app.state.searcher = searcher
        logger.info("search index loaded", extra={"load_seconds": round(load_seconds, 2), "products": products, "traced_steps": traced_steps})
        yield
        app.state.searcher = None
        telemetry.shutdown()

    app = FastAPI(
        title="Product Similarity Search",
        version="1.0.0",
        description="Returns products similar to a given product from the Amazon Fashion 2020 catalogue.",
        lifespan=lifespan,
    )
    app.state.searcher = None
    app.state.catalogue = None
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=telemetry.tracer_provider,
        meter_provider=telemetry.meter_provider,
        excluded_urls="health,ready",
    )

    def get_ready_searcher(request: Request) -> ProductSearcher:
        searcher = request.app.state.searcher
        if searcher is None:
            raise HTTPException(status_code=503, detail="Search index is not loaded yet")
        return searcher

    def get_catalogue(request: Request) -> ProductCatalogue:
        get_ready_searcher(request)
        catalogue = request.app.state.catalogue
        if catalogue is None:
            raise HTTPException(status_code=501, detail="This searcher does not expose a product catalogue")
        return catalogue

    async def run_with_limits(work: Callable[[], Result]) -> Result:
        if not limiter.try_acquire():
            service_metrics.shed_requests.add(1)
            raise ServiceOverloadedError
        service_metrics.in_flight_requests.add(1)

        def run_then_release() -> Result:
            try:
                return work()
            finally:
                limiter.release()
                service_metrics.in_flight_requests.add(-1)

        try:
            return await asyncio.wait_for(run_in_threadpool(run_then_release), timeout=settings.request_timeout_seconds)
        except asyncio.TimeoutError as error:
            service_metrics.timed_out_requests.add(1)
            raise RequestTimedOutError from error

    def lookup_similar_with_cache(searcher: ProductSearcher, product_id: str, num_similar: int) -> List[str]:
        span = trace.get_current_span()
        key = (product_id, num_similar)
        cached = cache.get(key)
        span.set_attribute("similarity.cache_hit", cached is not None)
        service_metrics.cache_lookups.add(1, {"result": "hit" if cached is not None else "miss"})
        if cached is None:
            cached = tuple(searcher.find_similar_products(product_id, num_similar))
            cache.put(key, cached)
        span.set_attribute("similarity.results", len(cached))
        return list(cached)

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
            return response
        finally:
            elapsed = time.perf_counter() - started
            route = find_route_path(request)
            if route not in ("/health", "/ready", "/"):
                service_metrics.request_duration.record(elapsed, {"route": route, "status_code": status_code})
                logger.info(
                    "request completed",
                    extra={
                        "method": request.method,
                        "route": route,
                        "status_code": status_code,
                        "duration_ms": round(elapsed * 1000, 2),
                        "product_id": request.query_params.get("product_id"),
                    },
                )

    @app.exception_handler(ProductNotFoundError)
    async def handle_unknown_product(request: Request, error: ProductNotFoundError):
        return JSONResponse(status_code=404, content={"detail": f"Product {error.args[0]!r} not found"})

    @app.exception_handler(ValueError)
    async def handle_invalid_value(request: Request, error: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(ServiceOverloadedError)
    async def handle_overload(request: Request, error: ServiceOverloadedError):
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests in progress, retry shortly"},
            headers={"Retry-After": str(settings.retry_after_seconds)},
        )

    @app.exception_handler(RequestTimedOutError)
    async def handle_timeout(request: Request, error: RequestTimedOutError):
        return JSONResponse(status_code=504, content={"detail": f"Search took longer than {settings.request_timeout_seconds} s"})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, error: Exception):
        logger.exception("unhandled error", extra={"route": find_route_path(request)})
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/", include_in_schema=False)
    def serve_frontend() -> FileResponse:
        return FileResponse(FRONTEND_PAGE)

    @app.get("/health", response_model=HealthStatus, tags=["operations"])
    def report_liveness() -> HealthStatus:
        return HealthStatus(status="ok")

    @app.get("/ready", response_model=HealthStatus, tags=["operations"])
    def report_readiness(request: Request) -> HealthStatus:
        get_ready_searcher(request)
        return HealthStatus(status="ready")

    @app.get("/find_similar_products", response_model=List[str], tags=["search"])
    async def get_similar_products(
        request: Request,
        product_id: str = Query(..., min_length=1, description="uniq_id of the query product"),
        num_similar: int = Query(10, ge=1, le=settings.max_num_similar, description="How many similar products to return"),
    ) -> List[str]:
        searcher = get_ready_searcher(request)
        product_id = product_id.strip()
        trace.get_current_span().set_attributes({"similarity.product_id": product_id, "similarity.num_similar": num_similar})
        return await run_with_limits(lambda: lookup_similar_with_cache(searcher, product_id, num_similar))

    @app.get("/explain_similar_products", response_model=List[SimilarProductExplanation], tags=["search"])
    async def explain_similar_products(
        request: Request,
        product_id: str = Query(..., min_length=1),
        num_similar: int = Query(10, ge=1, le=settings.max_num_similar),
    ) -> list[dict]:
        searcher = get_ready_searcher(request)
        return await run_with_limits(lambda: searcher.explain_similar_products(product_id.strip(), num_similar))

    @app.get("/products/search", response_model=List[ProductSummary], tags=["catalogue"])
    def search_products_by_name(
        request: Request,
        query: str = Query(..., min_length=2, max_length=100, description="Words that must all appear in the product name"),
        limit: int = Query(20, ge=1, le=50),
    ) -> list[dict]:
        return get_catalogue(request).search_by_name(query, limit)

    @app.get("/products/sample", response_model=List[ProductSummary], tags=["catalogue"])
    def sample_products(request: Request, count: int = Query(8, ge=1, le=24)) -> list[dict]:
        return get_catalogue(request).sample_products(count)

    @app.get("/products/lookup", response_model=List[ProductSummary], tags=["catalogue"])
    def lookup_products(request: Request, ids: List[str] = Query(..., max_length=100)) -> list[dict]:
        return get_catalogue(request).find_products(ids)

    @app.get("/products/{product_id}", response_model=ProductSummary, tags=["catalogue"])
    def get_product(request: Request, product_id: str) -> dict:
        product = get_catalogue(request).find_product(product_id.strip())
        if product is None:
            raise ProductNotFoundError(product_id)
        return product

    return app


configure_logging(get_settings())
app = create_app()
