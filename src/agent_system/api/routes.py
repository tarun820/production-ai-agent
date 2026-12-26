"""Service Edge HTTP routes powered by FastAPI and Pydantic contracts."""

import time
from datetime import UTC, datetime
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Response, status

from agent_system.api.deps import AppContainer, get_container
from agent_system.contracts.schemas import (
    ArchitectureStatusResponse,
    ChatRequest,
    ChatResponse,
    Citation,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentSummary,
    EvalSuiteReport,
    HealthResponse,
    LayerEvent,
    ReviewDecisionRequest,
    SearchRequest,
    SearchResult,
    SpanRecord,
    ThreadStateResponse,
    ToolCallRecord,
    TraceDetail,
    TraceSummary,
    UsageMetrics,
    UserMemoryCreateRequest,
    UserMemoryRecord,
)
from agent_system.data.chunker import chunk_text
from agent_system.evals.runner import run_offline_eval_suite
from agent_system.llm.gateway import BudgetExceededError
from agent_system.state.redis_store import build_cache_key

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Service Edge"])
async def health(container: AppContainer = Depends(get_container)) -> HealthResponse:
    """Check health across Postgres, pgvector, Redis, checkpointer, and LiteLLM providers."""
    pg_ok, vec_ok = await container.durable_store.health_check()
    redis_ok = await container.fast_state.health_check()
    all_ok = pg_ok and vec_ok and redis_ok and container.checkpointer_ok
    return HealthResponse(
        status="ok" if all_ok else "degraded",
        postgres_ok=pg_ok,
        pgvector_ok=vec_ok,
        redis_ok=redis_ok,
        checkpointer_ok=container.checkpointer_ok,
        llm_mode=container.settings.llm_mode,
        available_providers=container.settings.available_providers(),
    )


@router.get("/ready", tags=["Service Edge"])
async def ready(container: AppContainer = Depends(get_container)) -> dict[str, str]:
    pg_ok, vec_ok = await container.durable_store.health_check()
    redis_ok = await container.fast_state.health_check()
    if not (pg_ok and vec_ok and redis_ok):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dependencies not ready",
        )
    return {"status": "ready"}


@router.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(
    payload: ChatRequest,
    response: Response,
    container: AppContainer = Depends(get_container),
) -> ChatResponse:
    """Primary HTTP entry point crossing Service Edge, Contracts, Redis, LangGraph, Postgres, LiteLLM, and Observability."""
    req_started = time.perf_counter()
    request_id = f"req-{uuid4().hex[:12]}"
    trace_id = f"tr-{uuid4().hex[:16]}"
    layer_events: list[LayerEvent] = [
        LayerEvent(
            layer="SERVICE EDGE",
            component="Uvicorn + FastAPI (POST /chat)",
            status="ok",
            latency_ms=0.2,
            detail=f"thread={payload.thread_id}",
        ),
        LayerEvent(
            layer="CONTRACTS",
            component="Pydantic v2",
            status="ok",
            latency_ms=0.1,
            detail="ChatRequest validated",
        ),
    ]
    spans: list[SpanRecord] = []

    # 1. FAST STATE: Redis Rate Limit
    rl_started = time.perf_counter()
    rl = await container.fast_state.check_rate_limit(
        client_key=payload.session_id,
        limit=container.settings.rate_limit_requests,
        window_seconds=container.settings.rate_limit_window_seconds,
    )
    rl_ms = round((time.perf_counter() - rl_started) * 1000, 2)
    response.headers["X-RateLimit-Limit"] = str(rl.limit)
    response.headers["X-RateLimit-Remaining"] = str(rl.remaining)
    response.headers["X-RateLimit-Reset"] = str(rl.reset_epoch)

    if not rl.allowed:
        total_ms = round((time.perf_counter() - req_started) * 1000, 2)
        container.telemetry.enqueue(
            TraceSummary(
                trace_id=trace_id,
                request_id=request_id,
                thread_id=payload.thread_id,
                session_id=payload.session_id,
                query=payload.message,
                status="rate_limited",
                provider_used="none",
                model_used="none",
                cache_hit=False,
                total_tokens=0,
                cost_usd=0.0,
                latency_ms=total_ms,
                span_count=1,
                error_message="Redis rate limit exceeded",
                created_at=datetime.now(UTC),
            ),
            [
                SpanRecord(
                    span_id=f"sp-{uuid4().hex[:12]}",
                    trace_id=trace_id,
                    layer="FAST STATE",
                    name="redis.rate_limit",
                    status="error",
                    duration_ms=rl_ms,
                    attributes={"remaining": rl.remaining, "limit": rl.limit},
                )
            ],
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Retry after the current window resets.",
            headers={
                "X-RateLimit-Limit": str(rl.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(rl.reset_epoch),
            },
        )

    spans.append(
        SpanRecord(
            span_id=f"sp-{uuid4().hex[:12]}",
            trace_id=trace_id,
            layer="FAST STATE",
            name="redis.rate_limit",
            status="ok",
            duration_ms=rl_ms,
            attributes={"remaining": rl.remaining, "limit": rl.limit},
        )
    )

    # 2. FAST STATE: Redis TTL Response Cache lookup (plus Week 10 cross-conversation memory)
    mem_user_id = payload.user_id or payload.session_id
    container.memory_store.extract_from_message(
        user_id=mem_user_id,
        thread_id=payload.thread_id,
        message=payload.message,
    )
    user_memories = container.memory_store.list_for_user(mem_user_id)
    mem_sig = container.memory_store.signature(mem_user_id)
    cache_message = f"{payload.message}|mem={mem_sig}" if mem_sig else payload.message

    corpus_version = await container.durable_store.get_corpus_version()
    cache_key = build_cache_key(
        message=cache_message,
        corpus_version=corpus_version,
        model_tier=payload.model_tier,
        provider_preference=payload.provider_preference,
        top_k=payload.top_k,
    )
    if payload.use_cache and not payload.require_human_review:
        cache_started = time.perf_counter()
        cached = await container.fast_state.get_cached_response(cache_key)
        cache_ms = round((time.perf_counter() - cache_started) * 1000, 2)
        if cached is not None:
            session_data = await container.fast_state.get_session(payload.session_id)
            turns = int(session_data.get("turns", 0)) + 1
            threads = list(dict.fromkeys([*session_data.get("threads", []), payload.thread_id]))
            await container.fast_state.update_session(
                payload.session_id,
                {"turns": turns, "threads": threads[-10:]},
                container.settings.session_ttl_seconds,
            )
            await container.durable_store.append_message(
                payload.thread_id, payload.session_id, "user", payload.message
            )
            await container.durable_store.append_message(
                payload.thread_id, payload.session_id, "assistant", cached["answer"]
            )

            session_spend, _ = await container.fast_state.get_budget_spend(payload.session_id)
            budget_rem = round(max(0.0, container.settings.session_budget_usd - session_spend), 6)
            total_ms = round((time.perf_counter() - req_started) * 1000, 2)

            layer_events.append(
                LayerEvent(
                    layer="FAST STATE",
                    component="Redis TTL Cache",
                    status="hit",
                    latency_ms=cache_ms,
                    detail=f"corpus_v={corpus_version}, ttl={container.settings.cache_ttl_seconds}s",
                )
            )
            layer_events.append(
                LayerEvent(
                    layer="OBSERVABILITY",
                    component="Langfuse / Opik (Out of band)",
                    status="ok",
                    latency_ms=0.0,
                    detail="Trace queued asynchronously (cache hit)",
                )
            )
            spans.append(
                SpanRecord(
                    span_id=f"sp-{uuid4().hex[:12]}",
                    trace_id=trace_id,
                    layer="FAST STATE",
                    name="redis.cache_lookup",
                    status="ok",
                    duration_ms=cache_ms,
                    attributes={"cache_hit": True, "corpus_version": corpus_version},
                )
            )
            container.telemetry.enqueue(
                TraceSummary(
                    trace_id=trace_id,
                    request_id=request_id,
                    thread_id=payload.thread_id,
                    session_id=payload.session_id,
                    query=payload.message,
                    status="completed",
                    provider_used=cached["provider_used"],
                    model_used=cached["model_used"],
                    cache_hit=True,
                    total_tokens=0,
                    cost_usd=0.0,
                    latency_ms=total_ms,
                    span_count=len(spans),
                    created_at=datetime.now(UTC),
                ),
                spans,
            )
            return ChatResponse(
                request_id=request_id,
                thread_id=payload.thread_id,
                session_id=payload.session_id,
                checkpoint_id=None,
                status="completed",
                route_taken=cached["route_taken"],
                answer=cached["answer"],
                citations=[Citation(**c) for c in cached["citations"]],
                tool_calls=[ToolCallRecord(**t) for t in cached["tool_calls"]],
                user_memories=user_memories,
                cache_hit=True,
                provider_used=cached["provider_used"],
                model_used=cached["model_used"],
                usage=UsageMetrics(
                    prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=0.0
                ),
                budget_remaining_usd=budget_rem,
                trace_id=trace_id,
                latency_ms=total_ms,
                layer_events=layer_events,
            )

        layer_events.append(
            LayerEvent(
                layer="FAST STATE",
                component="Redis TTL Cache",
                status="miss",
                latency_ms=cache_ms,
                detail=f"corpus_v={corpus_version}, rl_rem={rl.remaining}",
            )
        )
        spans.append(
            SpanRecord(
                span_id=f"sp-{uuid4().hex[:12]}",
                trace_id=trace_id,
                layer="FAST STATE",
                name="redis.cache_lookup",
                status="ok",
                duration_ms=cache_ms,
                attributes={"cache_hit": False},
            )
        )

    # 3. DURABLE DATA: Load conversation history & run AGENT CORE (LangGraph)
    history = await container.durable_store.get_thread_messages(payload.thread_id)
    try:
        output, checkpoint_id, awaiting_review = await container.agent_runtime.run_chat(
            {
                "request_id": request_id,
                "thread_id": payload.thread_id,
                "session_id": payload.session_id,
                "query": payload.message,
                "top_k": payload.top_k,
                "model_tier": payload.model_tier,
                "provider_preference": payload.provider_preference,
                "require_human_review": payload.require_human_review,
                "user_memories": [m.model_dump(mode="json") for m in user_memories],
                "history": history,
                "layer_events": [],
                "span_records": [],
            }
        )
    except BudgetExceededError as exc:
        total_ms = round((time.perf_counter() - req_started) * 1000, 2)
        container.telemetry.enqueue(
            TraceSummary(
                trace_id=trace_id,
                request_id=request_id,
                thread_id=payload.thread_id,
                session_id=payload.session_id,
                query=payload.message,
                status="budget_exceeded",
                provider_used="none",
                model_used="none",
                cache_hit=False,
                total_tokens=0,
                cost_usd=0.0,
                latency_ms=total_ms,
                span_count=len(spans),
                error_message=str(exc),
                created_at=datetime.now(UTC),
            ),
            spans,
        )
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=str(exc),
        ) from exc

    graph_events = [LayerEvent(**ev) for ev in output.get("layer_events", [])]
    layer_events.extend(graph_events)
    for sp in output.get("span_records", []):
        spans.append(
            SpanRecord(
                span_id=f"sp-{uuid4().hex[:12]}",
                trace_id=trace_id,
                layer=sp["layer"],
                name=sp["name"],
                status=sp["status"],
                duration_ms=sp["duration_ms"],
                attributes=sp["attributes"],
            )
        )

    citations = [Citation(**c) for c in output.get("citations", [])]
    tool_calls = [ToolCallRecord(**t) for t in output.get("tool_calls", [])]
    usage = UsageMetrics(**output.get("usage", {}))
    provider_used = str(output.get("provider_used", "demo"))
    model_used = str(output.get("model_used", "demo/grounded-synthesizer-v1"))
    route_taken = str(output.get("route", "rag"))

    await container.durable_store.append_message(
        payload.thread_id, payload.session_id, "user", payload.message
    )

    if awaiting_review:
        chat_status = "awaiting_review"
        answer_text = str(output.get("draft_answer", ""))
        review_prompt = (
            "Execution paused at LangGraph Postgres checkpoint. Review the draft and submit "
            "approval or edits via POST /chat/resume."
        )
        layer_events.append(
            LayerEvent(
                layer="AGENT CORE",
                component="LangGraph Checkpoint",
                status="paused",
                latency_ms=0.0,
                detail=f"awaiting_review, checkpoint={checkpoint_id or 'mem'}",
            )
        )
    else:
        chat_status = "completed"
        answer_text = str(output.get("final_answer", ""))
        review_prompt = None
        await container.durable_store.append_message(
            payload.thread_id, payload.session_id, "assistant", answer_text
        )
        if payload.use_cache and not output.get("require_human_review"):
            await container.fast_state.set_cached_response(
                cache_key,
                {
                    "route_taken": route_taken,
                    "answer": answer_text,
                    "citations": [c.model_dump() for c in citations],
                    "tool_calls": [t.model_dump() for t in tool_calls],
                    "provider_used": provider_used,
                    "model_used": model_used,
                },
                container.settings.cache_ttl_seconds,
            )

    session_data = await container.fast_state.get_session(payload.session_id)
    turns = int(session_data.get("turns", 0)) + 1
    threads = list(dict.fromkeys([*session_data.get("threads", []), payload.thread_id]))
    await container.fast_state.update_session(
        payload.session_id,
        {"turns": turns, "threads": threads[-10:]},
        container.settings.session_ttl_seconds,
    )

    session_spend, _ = await container.fast_state.get_budget_spend(payload.session_id)
    budget_rem = round(max(0.0, container.settings.session_budget_usd - session_spend), 6)
    total_ms = round((time.perf_counter() - req_started) * 1000, 2)

    layer_events.append(
        LayerEvent(
            layer="OBSERVABILITY",
            component="Langfuse / Opik (Out of band)",
            status="ok",
            latency_ms=0.0,
            detail=f"sinks={','.join(container.telemetry.active_sinks())}",
        )
    )

    container.telemetry.enqueue(
        TraceSummary(
            trace_id=trace_id,
            request_id=request_id,
            thread_id=payload.thread_id,
            session_id=payload.session_id,
            query=payload.message,
            status=chat_status,
            provider_used=provider_used,
            model_used=model_used,
            cache_hit=False,
            total_tokens=usage.total_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=total_ms,
            span_count=len(spans),
            created_at=datetime.now(UTC),
        ),
        spans,
    )

    return ChatResponse(
        request_id=request_id,
        thread_id=payload.thread_id,
        session_id=payload.session_id,
        checkpoint_id=checkpoint_id,
        status=chat_status,
        route_taken=route_taken,
        answer=answer_text,
        citations=citations,
        tool_calls=tool_calls,
        user_memories=user_memories,
        cache_hit=False,
        provider_used=provider_used,
        model_used=model_used,
        usage=usage,
        budget_remaining_usd=budget_rem,
        trace_id=trace_id,
        latency_ms=total_ms,
        review_prompt=review_prompt,
        layer_events=layer_events,
    )


@router.post("/chat/resume", response_model=ChatResponse, tags=["Agent"])
async def resume_chat(
    payload: ReviewDecisionRequest,
    container: AppContainer = Depends(get_container),
) -> ChatResponse:
    """Resume a checkpointed LangGraph thread after human approval or rejection."""
    req_started = time.perf_counter()
    request_id = f"req-{uuid4().hex[:12]}"
    trace_id = f"tr-{uuid4().hex[:16]}"

    try:
        output, checkpoint_id = await container.agent_runtime.resume_chat(
            thread_id=payload.thread_id,
            approved=payload.approved,
            reviewer_note=payload.reviewer_note,
            edited_answer=payload.edited_answer,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    final_answer = str(output.get("final_answer", ""))
    chat_status = "completed" if payload.approved else "rejected"
    await container.durable_store.append_message(
        payload.thread_id, payload.session_id, "assistant", final_answer
    )

    citations = [Citation(**c) for c in output.get("citations", [])]
    tool_calls = [ToolCallRecord(**t) for t in output.get("tool_calls", [])]
    usage = UsageMetrics(**output.get("usage", {}))
    provider_used = str(output.get("provider_used", "demo"))
    model_used = str(output.get("model_used", "demo/grounded-synthesizer-v1"))
    session_spend, _ = await container.fast_state.get_budget_spend(payload.session_id)
    budget_rem = round(max(0.0, container.settings.session_budget_usd - session_spend), 6)
    total_ms = round((time.perf_counter() - req_started) * 1000, 2)

    events = [
        LayerEvent(
            layer="SERVICE EDGE",
            component="Uvicorn + FastAPI (POST /chat/resume)",
            status="ok",
            latency_ms=total_ms,
            detail=f"approved={payload.approved}",
        ),
        LayerEvent(
            layer="AGENT CORE",
            component="LangGraph Checkpoint Resume",
            status="ok" if payload.approved else "paused",
            latency_ms=total_ms,
            detail=f"checkpoint={checkpoint_id or 'mem'}",
        ),
        LayerEvent(
            layer="OBSERVABILITY",
            component="Langfuse / Opik (Out of band)",
            status="ok",
            latency_ms=0.0,
            detail="Resume span recorded",
        ),
    ]

    span = SpanRecord(
        span_id=f"sp-{uuid4().hex[:12]}",
        trace_id=trace_id,
        layer="AGENT CORE",
        name="langgraph.resume_checkpoint",
        status="ok" if payload.approved else "paused",
        duration_ms=total_ms,
        attributes={"approved": payload.approved, "thread_id": payload.thread_id},
    )
    container.telemetry.enqueue(
        TraceSummary(
            trace_id=trace_id,
            request_id=request_id,
            thread_id=payload.thread_id,
            session_id=payload.session_id,
            query=f"[resume] approved={payload.approved}",
            status=chat_status,
            provider_used=provider_used,
            model_used=model_used,
            cache_hit=False,
            total_tokens=0,
            cost_usd=0.0,
            latency_ms=total_ms,
            span_count=1,
            created_at=datetime.now(UTC),
        ),
        [span],
    )

    return ChatResponse(
        request_id=request_id,
        thread_id=payload.thread_id,
        session_id=payload.session_id,
        checkpoint_id=checkpoint_id,
        status=chat_status,
        route_taken=str(output.get("route", "rag")),
        answer=final_answer,
        citations=citations,
        tool_calls=tool_calls,
        cache_hit=False,
        provider_used=provider_used,
        model_used=model_used,
        usage=usage,
        budget_remaining_usd=budget_rem,
        trace_id=trace_id,
        latency_ms=total_ms,
        layer_events=events,
    )


@router.get("/chat/threads/{thread_id}", response_model=ThreadStateResponse, tags=["Agent"])
async def get_thread(
    thread_id: str,
    container: AppContainer = Depends(get_container),
) -> ThreadStateResponse:
    """Inspect durable conversation messages and LangGraph checkpoint state for a thread."""
    checkpoint_id, awaiting, pending_draft = await container.agent_runtime.get_thread_state(
        thread_id
    )
    messages = await container.durable_store.get_thread_messages(thread_id)
    return ThreadStateResponse(
        thread_id=thread_id,
        checkpoint_id=checkpoint_id,
        awaiting_review=awaiting,
        pending_draft=pending_draft,
        messages=messages,
    )


@router.post("/documents/ingest", response_model=DocumentIngestResponse, tags=["Durable Data"])
async def ingest_document(
    payload: DocumentIngestRequest,
    container: AppContainer = Depends(get_container),
) -> DocumentIngestResponse:
    """Chunk, embed, and index a document into Postgres + pgvector."""
    chunks = chunk_text(
        payload.content,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document produced zero non-empty chunks.",
        )
    embeddings = await container.embedder.embed_texts(chunks)
    summary, corpus_version = await container.durable_store.ingest_document(
        title=payload.title,
        source=payload.source,
        chunks=chunks,
        embeddings=embeddings,
        metadata=payload.metadata,
    )
    return DocumentIngestResponse(
        document=summary,
        chunks_indexed=len(chunks),
        embedding_dim=container.embedder.dim,
        corpus_version=corpus_version,
    )


@router.get("/documents", response_model=list[DocumentSummary], tags=["Durable Data"])
async def list_documents(container: AppContainer = Depends(get_container)) -> list[DocumentSummary]:
    return await container.durable_store.list_documents()


@router.post("/documents/search", response_model=list[SearchResult], tags=["Durable Data"])
async def search_documents(
    payload: SearchRequest,
    container: AppContainer = Depends(get_container),
) -> list[SearchResult]:
    vec = await container.embedder.embed_query(payload.query)
    return await container.durable_store.similarity_search(
        query_embedding=vec,
        top_k=payload.top_k,
        min_score=payload.min_score,
    )


@router.get("/traces", response_model=list[TraceSummary], tags=["Observability"])
async def list_traces(
    limit: int = 30,
    container: AppContainer = Depends(get_container),
) -> list[TraceSummary]:
    await container.telemetry.flush()
    return await container.durable_store.list_traces(limit=max(1, min(limit, 100)))


@router.get("/traces/{trace_id}", response_model=TraceDetail, tags=["Observability"])
async def get_trace(
    trace_id: str,
    container: AppContainer = Depends(get_container),
) -> TraceDetail:
    await container.telemetry.flush()
    detail = await container.durable_store.get_trace_detail(trace_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trace not found")
    return detail


@router.post("/evals/run", response_model=EvalSuiteReport, tags=["Quality / CI"])
async def run_evals(container: AppContainer = Depends(get_container)) -> EvalSuiteReport:
    """Run the offline AI evaluation suite against the configured runtime."""
    return await run_offline_eval_suite(
        runtime=container.agent_runtime,
        durable_store=container.durable_store,
    )


@router.get(
    "/metrics/architecture",
    response_model=ArchitectureStatusResponse,
    tags=["Observability"],
)
async def architecture_metrics(
    session_id: str = "default-session",
    container: AppContainer = Depends(get_container),
) -> ArchitectureStatusResponse:
    """Return live counts and budget status across all architectural layers."""
    await container.telemetry.flush()
    docs_count, chunks_count, traces_count = await container.durable_store.get_counts()
    corpus_version = await container.durable_store.get_corpus_version()
    session_spend, daily_spend = await container.fast_state.get_budget_spend(session_id)
    return ArchitectureStatusResponse(
        documents_count=docs_count,
        chunks_count=chunks_count,
        traces_count=traces_count,
        corpus_version=corpus_version,
        session_spend_usd=session_spend,
        session_budget_usd=container.settings.session_budget_usd,
        daily_spend_usd=daily_spend,
        daily_budget_usd=container.settings.daily_budget_usd,
        available_providers=container.settings.available_providers(),
        observability_sinks=container.telemetry.active_sinks(),
    )


@router.get("/memories/{user_id}", response_model=list[UserMemoryRecord], tags=["Agent Memory"])
async def list_user_memories(
    user_id: str,
    container: AppContainer = Depends(get_container),
) -> list[UserMemoryRecord]:
    """List durable cross-conversation memories scoped by user_id."""
    return container.memory_store.list_for_user(user_id)


@router.post(
    "/memories",
    response_model=UserMemoryRecord,
    status_code=status.HTTP_201_CREATED,
    tags=["Agent Memory"],
)
async def create_user_memory(
    payload: UserMemoryCreateRequest,
    container: AppContainer = Depends(get_container),
) -> UserMemoryRecord:
    """Explicitly save a cross-conversation user memory."""
    return container.memory_store.save(
        user_id=payload.user_id,
        memory_type=payload.memory_type,
        key=payload.key,
        content=payload.content,
        source_thread_id=payload.source_thread_id,
    )


@router.get("/mcp/manifest", tags=["MCP"])
async def mcp_manifest(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    """Inspect tools exposed over the Model Context Protocol (MCP) server."""
    tools = await container.mcp_server.list_tools()
    return {
        "server_name": container.mcp_server.name,
        "tools": [{"name": t.name, "description": t.description} for t in tools],
    }
