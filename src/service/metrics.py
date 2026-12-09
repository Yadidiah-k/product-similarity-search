import time
from typing import Callable

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, Histogram, ProcessCollector, generate_latest
from prometheus_client.core import CounterMetricFamily
from prometheus_client.registry import Collector

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
UNTRACKED_ROUTES = ("/metrics", "/health", "/ready")
CONTENT_TYPE = CONTENT_TYPE_LATEST


class CacheCounts(Collector):
    def __init__(self, cache_info: Callable):
        self.cache_info = cache_info

    def collect(self):
        info = self.cache_info()
        lookups = CounterMetricFamily("result_cache_lookups", "Result cache lookups by outcome", labels=["result"])
        lookups.add_metric(["hit"], info.hits)
        lookups.add_metric(["miss"], info.misses)
        yield lookups


class ServiceMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        self.request_seconds = Histogram(
            "http_request_duration_seconds", "Time to answer a request", ["method", "route", "status"],
            buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        self.requests_in_flight = Gauge("http_requests_in_flight", "Requests being handled right now", registry=self.registry)
        self.search_seconds = Histogram(
            "search_duration_seconds", "Time spent in the search itself, on result cache misses",
            buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        self.products_loaded = Gauge("products_loaded", "Products in the loaded search index", registry=self.registry)
        self.index_load_seconds = Gauge("index_load_seconds", "Seconds taken to load the search index at startup", registry=self.registry)

    def watch_cache(self, cache_info: Callable) -> None:
        self.registry.register(CacheCounts(cache_info))

    def render(self) -> bytes:
        return generate_latest(self.registry)


class MetricsMiddleware:
    def __init__(self, app, metrics: ServiceMetrics):
        self.app = app
        self.metrics = metrics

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

        self.metrics.requests_in_flight.inc()
        try:
            await self.app(scope, receive, send_and_note_status)
        finally:
            self.metrics.requests_in_flight.dec()
            route = getattr(scope.get("route"), "path", "unmatched")
            if route not in UNTRACKED_ROUTES:
                self.metrics.request_seconds.labels(scope["method"], route, str(status)).observe(time.perf_counter() - started)
