import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, Request, Response
from starlette.concurrency import run_in_threadpool

from service.errors import IndexNotReady, ProductNotFound, register_error_handlers
from service.metrics import CONTENT_TYPE, MetricsMiddleware, ServiceMetrics
from service.request_logging import configure_logging, register_request_logging
from service.schemas import Status, num_similar_query, product_id_query
from service.settings import ServiceSettings, get_service_settings
from service.state import ServiceState
from similarity.config import Settings, get_settings
from similarity.search import ProductNotFoundError, SimilaritySearch

logger = logging.getLogger("service.app")


def make_cached_lookup(search: SimilaritySearch, cache_size: int, metrics: ServiceMetrics):
    @lru_cache(maxsize=cache_size)
    def lookup(product_id: str, num_similar: int) -> tuple[str, ...]:
        with metrics.search_seconds.time():
            return tuple(search.find_similar_products(product_id, num_similar))

    return lookup


def require_ready(request: Request) -> ServiceState:
    state = request.app.state.service_state
    if not state.is_ready:
        raise IndexNotReady()
    return state


def create_app(search_settings: Settings | None = None, service_settings: ServiceSettings | None = None) -> FastAPI:
    search_settings = search_settings or get_settings()
    service_settings = service_settings or get_service_settings()
    configure_logging(service_settings.log_level)
    state = ServiceState()
    metrics = ServiceMetrics()

    @asynccontextmanager
    async def load_search_before_serving(app: FastAPI):
        started = time.perf_counter()
        search = await run_in_threadpool(SimilaritySearch.load, search_settings)
        state.lookup = make_cached_lookup(search, service_settings.api_cache_size, metrics)
        metrics.watch_cache(state.lookup.cache_info)
        load_seconds = time.perf_counter() - started
        metrics.products_loaded.set(len(search.products))
        metrics.index_load_seconds.set(load_seconds)
        logger.info("loaded %d products in %.1f s", len(search.products), load_seconds)
        yield
        state.lookup = None

    app = FastAPI(
        title="Product similarity search",
        description="Returns the products most similar to a given Amazon India fashion product.",
        lifespan=load_search_before_serving,
    )
    app.state.service_state = state
    register_error_handlers(app)
    register_request_logging(app)
    app.add_middleware(MetricsMiddleware, metrics=metrics)

    @app.get("/health", response_model=Status, tags=["operations"])
    def report_alive() -> Status:
        return Status(status="ok")

    @app.get("/ready", response_model=Status, tags=["operations"])
    def report_ready(request: Request) -> Status:
        require_ready(request)
        return Status(status="ready")

    @app.get("/metrics", include_in_schema=False)
    def expose_metrics() -> Response:
        return Response(content=metrics.render(), media_type=CONTENT_TYPE)

    @app.get("/find_similar_products", response_model=list[str], tags=["search"])
    async def find_similar_products(
        request: Request, product_id: str = product_id_query(), num_similar: int = num_similar_query()
    ) -> list[str]:
        lookup = require_ready(request).lookup
        try:
            return list(lookup(product_id.strip(), num_similar))
        except ProductNotFoundError:
            raise ProductNotFound(product_id)

    return app


app = create_app()
