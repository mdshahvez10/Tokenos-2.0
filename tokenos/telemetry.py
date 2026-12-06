"""OpenTelemetry tracing: one span per run, LLM call, tool call and controller decision.

TODO(future work): OTLP exporter and Prometheus metrics.
"""

from __future__ import annotations

from functools import lru_cache

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

from tokenos import __version__
from tokenos.config import get_settings


@lru_cache
def get_tracer() -> trace.Tracer:
    provider = TracerProvider(resource=Resource.create({"service.name": "tokenos", "service.version": __version__}))
    if get_settings().otel_exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    return trace.get_tracer("tokenos")
