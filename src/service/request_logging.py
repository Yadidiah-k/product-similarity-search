import logging
import time

from fastapi import FastAPI

logger = logging.getLogger("service.requests")
QUIET_PATHS = ("/health", "/ready", "/metrics")


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")


class RequestLoggingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500

        async def send_and_note_status(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_note_status)
        finally:
            if scope["path"] not in QUIET_PATHS:
                logger.log(
                    logging.WARNING if status >= 400 else logging.DEBUG,
                    "%s %s?%s -> %d in %.1f ms",
                    scope["method"], scope["path"], scope["query_string"].decode(), status, 1000 * (time.perf_counter() - started),
                )


def register_request_logging(app: FastAPI) -> None:
    app.add_middleware(RequestLoggingMiddleware)
