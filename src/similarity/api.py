from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Callable, List, Protocol

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from similarity.config import get_settings
from similarity.search import ProductNotFoundError

logger = logging.getLogger("similarity.api")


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


def load_searcher_from_artifacts() -> ProductSearcher:
    from similarity.search import SimilaritySearcher

    return SimilaritySearcher.from_artifacts(get_settings())


def build_cached_lookup(searcher: ProductSearcher, cache_size: int) -> Callable[[str, int], tuple[str, ...]]:
    @lru_cache(maxsize=cache_size)
    def cached_lookup(product_id: str, num_similar: int) -> tuple[str, ...]:
        return tuple(searcher.find_similar_products(product_id, num_similar))

    return cached_lookup


def get_ready_searcher(request: Request) -> ProductSearcher:
    searcher = getattr(request.app.state, "searcher", None)
    if searcher is None:
        raise HTTPException(status_code=503, detail="Search index is not loaded yet")
    return searcher


def create_app(load_searcher: Callable[[], ProductSearcher] = load_searcher_from_artifacts) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = time.perf_counter()
        app.state.searcher = load_searcher()
        app.state.cached_lookup = build_cached_lookup(app.state.searcher, settings.api_cache_size)
        logger.info("search index loaded in %.1f s", time.perf_counter() - started)
        yield
        app.state.searcher = None

    app = FastAPI(
        title="Product Similarity Search",
        version="1.0.0",
        description="Returns products similar to a given product from the Amazon Fashion 2020 catalogue.",
        lifespan=lifespan,
    )
    app.state.searcher = None

    @app.middleware("http")
    async def log_request_timing(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
        logger.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @app.exception_handler(ProductNotFoundError)
    async def handle_unknown_product(request: Request, error: ProductNotFoundError):
        return JSONResponse(status_code=404, content={"detail": f"Product {error.args[0]!r} not found"})

    @app.exception_handler(ValueError)
    async def handle_invalid_value(request: Request, error: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, error: Exception):
        logger.exception("unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/health", response_model=HealthStatus, tags=["operations"])
    def report_liveness() -> HealthStatus:
        return HealthStatus(status="ok")

    @app.get("/ready", response_model=HealthStatus, tags=["operations"])
    def report_readiness(request: Request) -> HealthStatus:
        get_ready_searcher(request)
        return HealthStatus(status="ready")

    @app.get("/find_similar_products", response_model=List[str], tags=["search"])
    def get_similar_products(
        request: Request,
        product_id: str = Query(..., min_length=1, description="uniq_id of the query product"),
        num_similar: int = Query(10, ge=1, le=settings.max_num_similar, description="How many similar products to return"),
    ) -> List[str]:
        get_ready_searcher(request)
        return list(request.app.state.cached_lookup(product_id.strip(), num_similar))

    @app.get("/explain_similar_products", response_model=List[SimilarProductExplanation], tags=["search"])
    def explain_similar_products(
        request: Request,
        product_id: str = Query(..., min_length=1),
        num_similar: int = Query(10, ge=1, le=settings.max_num_similar),
    ) -> list[dict]:
        return get_ready_searcher(request).explain_similar_products(product_id.strip(), num_similar)

    return app


logging.basicConfig(level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
