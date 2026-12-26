"""Out-of-band telemetry collector and async dispatcher to Langfuse, Opik, and Postgres."""

import asyncio
import contextlib
import time
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from langfuse import Langfuse
from opik import Opik

from agent_system.config import Settings
from agent_system.contracts.schemas import SpanRecord, TraceSummary
from agent_system.data.postgres import DurableStore


class TraceCollector:
    """In-request span accumulator that emits out-of-band without blocking the critical path."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or f"tr-{uuid4().hex[:16]}"
        self.spans: list[SpanRecord] = []

    def add_span(
        self,
        *,
        layer: str,
        name: str,
        duration_ms: float,
        status: Literal["ok", "error", "paused"] = "ok",
        attributes: dict[str, Any] | None = None,
        parent_span_id: str | None = None,
    ) -> SpanRecord:
        span = SpanRecord(
            span_id=f"sp-{uuid4().hex[:12]}",
            trace_id=self.trace_id,
            parent_span_id=parent_span_id,
            layer=layer,
            name=name,
            status=status,
            duration_ms=round(duration_ms, 2),
            attributes=attributes or {},
            started_at=datetime.now(UTC),
        )
        self.spans.append(span)
        return span

    @contextlib.contextmanager
    def span(
        self,
        layer: str,
        name: str,
        attributes: dict[str, Any] | None = None,
    ):
        started = time.perf_counter()
        attrs = dict(attributes or {})
        status: Literal["ok", "error", "paused"] = "ok"
        try:
            yield attrs
        except Exception as exc:
            status = "error"
            attrs["error"] = str(exc)
            raise
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            self.add_span(
                layer=layer,
                name=name,
                duration_ms=elapsed,
                status=status,
                attributes=attrs,
            )


class OutOfBandTelemetry:
    """Asynchronous background dispatcher to Postgres, Langfuse, and Opik."""

    def __init__(self, settings: Settings, durable_store: DurableStore) -> None:
        self.settings = settings
        self.durable_store = durable_store
        self._queue: asyncio.Queue[tuple[TraceSummary, list[SpanRecord]]] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._langfuse: Langfuse | None = None
        self._opik: Opik | None = None

    def active_sinks(self) -> list[str]:
        sinks = ["postgres-trace-store"]
        if self._langfuse is not None:
            sinks.append("langfuse")
        if self._opik is not None:
            sinks.append("opik")
        return sinks

    async def start(self) -> None:
        if self.settings.langfuse_public_key and self.settings.langfuse_secret_key:
            try:
                self._langfuse = Langfuse(
                    public_key=self.settings.langfuse_public_key,
                    secret_key=self.settings.langfuse_secret_key,
                    host=self.settings.langfuse_host,
                )
            except Exception:
                self._langfuse = None

        if self.settings.opik_api_key:
            try:
                self._opik = Opik(
                    api_key=self.settings.opik_api_key,
                    workspace=self.settings.opik_workspace,
                    project_name=self.settings.opik_project_name,
                )
            except Exception:
                self._opik = None

        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker(), name="telemetry-worker")

    async def stop(self) -> None:
        await self.flush()
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None
        if self._langfuse is not None:
            with contextlib.suppress(Exception):
                self._langfuse.flush()
        if self._opik is not None:
            with contextlib.suppress(Exception):
                self._opik.flush()

    def enqueue(self, trace: TraceSummary, spans: list[SpanRecord]) -> None:
        """Non-blocking out-of-band submission from FastAPI / LangGraph / LiteLLM."""
        self._queue.put_nowait((trace, spans))

    async def flush(self) -> None:
        """Drain pending out-of-band events (used in tests and graceful shutdown)."""
        if self._worker_task is not None:
            await self._queue.join()
            return
        while not self._queue.empty():
            trace, spans = self._queue.get_nowait()
            try:
                await self._dispatch(trace, spans)
            finally:
                self._queue.task_done()

    async def _worker(self) -> None:
        while True:
            trace, spans = await self._queue.get()
            try:
                await self._dispatch(trace, spans)
            except Exception:
                # Telemetry must never crash the application worker
                pass
            finally:
                self._queue.task_done()

    async def _dispatch(self, trace: TraceSummary, spans: list[SpanRecord]) -> None:
        await self.durable_store.save_trace(trace, spans)
        if self._langfuse is not None:
            await asyncio.to_thread(self._send_langfuse, trace, spans)
        if self._opik is not None:
            await asyncio.to_thread(self._send_opik, trace, spans)

    def _send_langfuse(self, trace: TraceSummary, spans: list[SpanRecord]) -> None:
        if self._langfuse is None:
            return
        try:
            root = self._langfuse.start_observation(
                name="fastapi.post_chat",
                as_type="agent",
                input={"query": trace.query, "thread_id": trace.thread_id},
                output={"status": trace.status},
                model=trace.model_used,
                usage_details={"total_tokens": trace.total_tokens},
                cost_details={"total": trace.cost_usd},
                metadata={
                    "trace_id": trace.trace_id,
                    "provider": trace.provider_used,
                    "cache_hit": trace.cache_hit,
                },
            )
            for sp in spans:
                child = root.start_observation(
                    name=f"{sp.layer}.{sp.name}",
                    as_type="span",
                    metadata={"duration_ms": sp.duration_ms, **sp.attributes},
                )
                child.end()
            root.end()
        except Exception:
            pass

    def _send_opik(self, trace: TraceSummary, spans: list[SpanRecord]) -> None:
        if self._opik is None:
            return
        try:
            opik_trace = self._opik.trace(
                name="fastapi.post_chat",
                input={"query": trace.query, "session_id": trace.session_id},
                output={"status": trace.status, "model": trace.model_used},
                thread_id=trace.thread_id,
                metadata={
                    "trace_id": trace.trace_id,
                    "provider": trace.provider_used,
                    "total_tokens": trace.total_tokens,
                    "cost_usd": trace.cost_usd,
                    "latency_ms": trace.latency_ms,
                },
            )
            for sp in spans:
                span = opik_trace.span(
                    name=f"{sp.layer}.{sp.name}",
                    metadata={"duration_ms": sp.duration_ms, **sp.attributes},
                )
                span.end()
            opik_trace.end()
        except Exception:
            pass
