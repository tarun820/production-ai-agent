"""Dependency container and FastAPI lifespan wiring."""

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from mcp.server.mcpserver import MCPServer

from agent_system.agent.graph import AgentRuntime
from agent_system.config import Settings, get_settings
from agent_system.data.chunker import chunk_text
from agent_system.data.embeddings import Embedder, create_embedder
from agent_system.data.knowledge_seed import DEFAULT_KNOWLEDGE_DOCS
from agent_system.data.postgres import DurableStore, PostgresStore
from agent_system.llm.gateway import ModelGateway
from agent_system.mcp_server import create_agent_mcp_server
from agent_system.memory.long_term import LongTermUserMemoryStore
from agent_system.observability.telemetry import OutOfBandTelemetry
from agent_system.state.redis_store import FastStateStore, RedisFastStateStore


@dataclass
class AppContainer:
    """Wired runtime dependencies shared across FastAPI endpoints."""

    settings: Settings
    durable_store: DurableStore
    fast_state: FastStateStore
    embedder: Embedder
    model_gateway: ModelGateway
    telemetry: OutOfBandTelemetry
    agent_runtime: AgentRuntime
    memory_store: LongTermUserMemoryStore
    mcp_server: MCPServer
    checkpointer_ok: bool = True
    exit_stack: AsyncExitStack = field(default_factory=AsyncExitStack)

    async def shutdown(self) -> None:
        await self.telemetry.stop()
        await self.exit_stack.aclose()
        await self.fast_state.close()
        await self.durable_store.close()


async def seed_default_corpus_if_empty(
    durable_store: DurableStore,
    embedder: Embedder,
) -> int:
    """Seed initial architecture docs when the knowledge base is empty."""
    docs_count, _, _ = await durable_store.get_counts()
    if docs_count > 0:
        return 0

    seeded = 0
    for doc in DEFAULT_KNOWLEDGE_DOCS:
        chunks = chunk_text(doc["content"])
        embeddings = await embedder.embed_texts(chunks)
        await durable_store.ingest_document(
            title=doc["title"],
            source=doc["source"],
            chunks=chunks,
            embeddings=embeddings,
            metadata=doc["metadata"],
        )
        seeded += 1
    return seeded


async def build_container(
    settings: Settings | None = None,
    *,
    durable_store: DurableStore | None = None,
    fast_state: FastStateStore | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    auto_seed: bool = True,
) -> AppContainer:
    """Initialize all 9 layers + memory & MCP and return a ready AppContainer."""
    cfg = settings or get_settings()
    exit_stack = AsyncExitStack()

    store: DurableStore = durable_store or PostgresStore(
        dsn=cfg.database_url,
        embedding_dim=cfg.embedding_dim,
    )
    await store.initialize()

    redis_store: FastStateStore = fast_state or RedisFastStateStore(redis_url=cfg.redis_url)
    await redis_store.initialize()

    embedder = create_embedder(cfg)

    active_checkpointer = checkpointer
    checkpointer_ok = True
    if active_checkpointer is None:
        try:
            pg_saver = await exit_stack.enter_async_context(
                AsyncPostgresSaver.from_conn_string(cfg.database_url)
            )
            await pg_saver.setup()
            active_checkpointer = pg_saver
        except Exception:
            checkpointer_ok = False
            active_checkpointer = None

    gateway = ModelGateway(settings=cfg, fast_state=redis_store, durable_store=store)
    telemetry = OutOfBandTelemetry(settings=cfg, durable_store=store)
    await telemetry.start()

    runtime = AgentRuntime(
        durable_store=store,
        embedder=embedder,
        model_gateway=gateway,
        checkpointer=active_checkpointer,
    )
    memory_store = LongTermUserMemoryStore()
    mcp_server = create_agent_mcp_server(
        durable_store=store,
        embedder=embedder,
        memory_store=memory_store,
    )

    if auto_seed:
        await seed_default_corpus_if_empty(store, embedder)

    return AppContainer(
        settings=cfg,
        durable_store=store,
        fast_state=redis_store,
        embedder=embedder,
        model_gateway=gateway,
        telemetry=telemetry,
        agent_runtime=runtime,
        memory_store=memory_store,
        mcp_server=mcp_server,
        checkpointer_ok=checkpointer_ok,
        exit_stack=exit_stack,
    )


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the lifespan-initialized AppContainer."""
    return request.app.state.container
