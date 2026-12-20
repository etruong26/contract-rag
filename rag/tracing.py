"""Send traces to Phoenix so you can see every step of every question.

setup(cfg) does two things:
  1. points OpenTelemetry at Phoenix (http://localhost:6006/v1/traces)
  2. auto-instruments the Anthropic SDK, so every Claude call becomes an LLM span

Our own steps (search, rerank, ...) are wrapped with span(...). Retrieval spans use the
OpenInference "RETRIEVER" kind and list the returned chunks, so Phoenix shows them as documents.
If tracing is off or Phoenix isn't running, everything still works; spans just go nowhere.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

from opentelemetry import trace

_ready = False


def setup(cfg: dict) -> None:
    global _ready
    t = cfg.get("tracing", {})
    if _ready or not t.get("enabled"):
        return
    try:
        from phoenix.otel import register
        register(project_name=t["project"], endpoint=t["endpoint"], auto_instrument=True, verbose=False)
        _ready = True
    except Exception as exc:  # Phoenix missing or unreachable: carry on without tracing
        print(f"[tracing] disabled: {exc}")


tracer = trace.get_tracer("contract-rag")


@contextmanager
def span(name: str, kind: str = "CHAIN", input_value: str | None = None, **attrs):
    with tracer.start_as_current_span(name) as s:
        s.set_attribute("openinference.span.kind", kind)
        if input_value is not None:
            s.set_attribute("input.value", input_value)
        for k, v in attrs.items():
            s.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
        yield s


def record_documents(s, hits) -> None:
    """Attach retrieved chunks to a RETRIEVER span in the format Phoenix understands."""
    for i, h in enumerate(hits):
        s.set_attribute(f"retrieval.documents.{i}.document.id", str(h.chunk_id))
        s.set_attribute(f"retrieval.documents.{i}.document.score", float(h.score))
        s.set_attribute(f"retrieval.documents.{i}.document.content", h.content[:2000])
        s.set_attribute(f"retrieval.documents.{i}.document.metadata", json.dumps(
            {"contract_id": h.contract_id, "section": h.section}))