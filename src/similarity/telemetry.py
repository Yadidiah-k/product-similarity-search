from __future__ import annotations

import functools
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from types import ModuleType

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

from similarity.config import Settings

STANDARD_LOG_RECORD_FIELDS = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


class JsonLogFormatter(logging.Formatter):
    def __init__(self, service_name: str):
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": self.service_name,
        }
        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid:
            entry["trace_id"] = format(span_context.trace_id, "032x")
            entry["span_id"] = format(span_context.span_id, "016x")
        entry.update({key: value for key, value in vars(record).items() if key not in STANDARD_LOG_RECORD_FIELDS})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(settings: Settings) -> None:
    handler = logging.StreamHandler(sys.stdout)
    if settings.log_format == "json":
        handler.setFormatter(JsonLogFormatter(settings.service_name))
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True
    logging.getLogger("uvicorn.access").disabled = True


@dataclass
class ServiceMetrics:
    request_duration: metrics.Histogram
    cache_lookups: metrics.Counter
    shed_requests: metrics.Counter
    timed_out_requests: metrics.Counter
    in_flight_requests: metrics.UpDownCounter
    index_load_duration: metrics.Histogram
    index_products: metrics.Gauge


def create_service_metrics(meter: metrics.Meter) -> ServiceMetrics:
    return ServiceMetrics(
        request_duration=meter.create_histogram(
            "similarity.request.duration", unit="s", description="Time to answer an HTTP request",
            explicit_bucket_boundaries_advisory=[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5],
        ),
        cache_lookups=meter.create_counter("similarity.cache.lookups", description="Result cache lookups by outcome"),
        shed_requests=meter.create_counter("similarity.requests.shed", description="Requests rejected with 429 because the pod was full"),
        timed_out_requests=meter.create_counter("similarity.requests.timed_out", description="Requests that hit the timeout"),
        in_flight_requests=meter.create_up_down_counter("similarity.requests.in_flight", description="Search requests being processed"),
        index_load_duration=meter.create_histogram("similarity.index.load.duration", unit="s", description="Time to load search artifacts"),
        index_products=meter.create_gauge("similarity.index.products", description="Products in the loaded index"),
    )


@dataclass
class Telemetry:
    tracer: trace.Tracer
    metrics: ServiceMetrics
    tracer_provider: TracerProvider | None = None
    meter_provider: MeterProvider | None = None

    def shutdown(self) -> None:
        if self.tracer_provider is not None:
            self.tracer_provider.shutdown()
        if self.meter_provider is not None:
            self.meter_provider.shutdown()


def build_telemetry(
    settings: Settings,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
) -> Telemetry:
    use_exporters = settings.otel_enabled or span_exporter is not None or metric_reader is not None
    if not use_exporters:
        return Telemetry(trace.get_tracer("similarity"), create_service_metrics(metrics.get_meter("similarity")))

    resource = Resource.create({"service.name": settings.service_name, "service.version": "1.0.0"})
    tracer_provider = TracerProvider(resource=resource)
    if span_exporter is not None:
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))

    if metric_reader is None:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        metric_reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(), export_interval_millis=settings.otel_metric_export_interval_ms
        )
    meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])

    return Telemetry(
        tracer=tracer_provider.get_tracer("similarity"),
        metrics=create_service_metrics(meter_provider.get_meter("similarity")),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )


def wrap_with_span(owner: object, attribute: str, span_name: str, tracer: trace.Tracer) -> bool:
    original = getattr(owner, attribute, None)
    if original is None:
        return False
    original = getattr(original, "_untraced", original)

    @functools.wraps(original)
    def traced(*args, **kwargs):
        with tracer.start_as_current_span(span_name):
            return original(*args, **kwargs)

    traced._traced_span_name = span_name
    traced._untraced = original
    setattr(owner, attribute, traced)
    return True


def instrument_search_steps(searcher: object, search_module: ModuleType, tracer: trace.Tracer) -> list[str]:
    targets = [
        (searcher, "retrieve_candidate_positions", "search.retrieve_candidates"),
        (searcher, "compute_candidate_image_similarity", "search.image_similarity"),
        (search_module, "score_candidates", "search.score_candidates"),
        (searcher, "collapse_near_duplicate_results", "search.collapse_near_duplicates"),
    ]
    return [span for owner, attribute, span in targets if wrap_with_span(owner, attribute, span, tracer)]
