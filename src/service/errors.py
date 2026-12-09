import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("service.errors")


class ProductNotFound(Exception):
    def __init__(self, product_id: str):
        self.product_id = product_id


class IndexNotReady(Exception):
    pass


async def explain_product_not_found(request: Request, error: ProductNotFound) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": f"Unknown product_id: {error.product_id}"})


async def explain_index_not_ready(request: Request, error: IndexNotReady) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "The search index is still loading"})


async def explain_unexpected_error(request: Request, error: Exception) -> JSONResponse:
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ProductNotFound, explain_product_not_found)
    app.add_exception_handler(IndexNotReady, explain_index_not_ready)
    app.add_exception_handler(Exception, explain_unexpected_error)
