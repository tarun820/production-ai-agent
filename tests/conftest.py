"""Shared pytest fixtures for offline API, unit, and evaluation tests."""

from collections.abc import AsyncIterator

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from agent_system.api.deps import AppContainer, build_container
from agent_system.config import Settings
from agent_system.data.postgres import InMemoryDurableStore
from agent_system.main import create_app
from agent_system.state.redis_store import InMemoryFastStateStore


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        llm_mode="demo",
        embedding_provider="local",
        rate_limit_requests=25,
        rate_limit_window_seconds=60,
        session_budget_usd=0.50,
        daily_budget_usd=5.00,
        cache_ttl_seconds=120,
    )


@pytest.fixture
async def offline_container(test_settings: Settings) -> AsyncIterator[AppContainer]:
    container = await build_container(
        test_settings,
        durable_store=InMemoryDurableStore(),
        fast_state=InMemoryFastStateStore(),
        checkpointer=MemorySaver(),
        auto_seed=True,
    )
    try:
        yield container
    finally:
        await container.shutdown()


@pytest.fixture
async def api_client(offline_container: AppContainer) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(container_override=offline_container)
    transport = httpx.ASGITransport(app=app)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
        app.router.lifespan_context(app),
    ):
        yield client
