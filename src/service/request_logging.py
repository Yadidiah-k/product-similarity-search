import logging
import time

from fastapi import FastAPI, Request

logger = logging.getLogger("service.requests")
QUIET_PATHS = ("/health", "/ready")


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")


async def log_each_request(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    if request.url.path not in QUIET_PATHS:
        logger.info(
            "%s %s?%s -> %d in %.1f ms",
            request.method, request.url.path, request.url.query, response.status_code, 1000 * (time.perf_counter() - started),
        )
    return response


def register_request_logging(app: FastAPI) -> None:
    app.middleware("http")(log_each_request)
