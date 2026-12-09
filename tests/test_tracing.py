import json
from unittest.mock import Mock

import pytest

from src.llm import GroqProvider
from src.rag_pipeline import answer_query
from src.retriever import Evidence, RetrievalResult


def test_advisory_trace_hierarchy_usage_and_privacy(monkeypatch):
    langfuse = pytest.importorskip("langfuse")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-trace-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-trace-test")
    monkeypatch.setenv("BIOSHIELD_TRACE_CONTENT", "false")
    exporter = InMemorySpanExporter()
    client = langfuse.Langfuse(span_exporter=exporter, tracer_provider=TracerProvider())
    monkeypatch.setattr(langfuse, "get_client", lambda: client)
    provider = GroqProvider(api_key="private-test-key", model="trace-test-model")
    provider.transport = Mock()
    response = provider.transport.post.return_value
    response.status_code = 200
    response.json.return_value = {
        "choices": [{"message": {"content": "invalid-json-fixture"}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
    }
    retriever = Mock()
    retriever.retrieve.return_value = RetrievalResult([Evidence("private-test-evidence", distance=0.1)])
    result = answer_query("private-test-query", retriever, provider, threshold=0.2)
    client.flush()
    spans = {span.name: span for span in exporter.get_finished_spans()}
    root = spans["bioshield-advisory"]
    generation = spans["generate-advisory"]
    assert generation.parent.span_id == spans["retrieve-advisory-evidence"].parent.span_id == root.context.span_id
    assert result.status == "INVALID_MODEL_OUTPUT"
    attrs = str([dict(span.attributes) for span in spans.values()])
    for private in ("private-test-query", "private-test-evidence", "private-test-key", "invalid-json-fixture"):
        assert private not in attrs
    assert result.status in str(root.attributes)
    assert generation.attributes["langfuse.observation.model.name"] == "trace-test-model"
    assert json.loads(generation.attributes["langfuse.observation.usage_details"]) == {
        "input": 12, "output": 4, "total": 16,
    }
