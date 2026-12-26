"""Integration tests against real Docker Postgres + pgvector and Redis services."""

import httpx
import pytest

from agent_system.api.deps import build_container
from agent_system.config import Settings
from agent_system.main import create_app


@pytest.mark.integration
async def test_live_postgres_pgvector_redis_and_checkpoints() -> None:
    settings = Settings(llm_mode="demo", embedding_provider="local")
    container = await build_container(settings, auto_seed=True)
    app = create_app(container_override=container)
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://live") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            h = health.json()
            assert h["postgres_ok"] is True
            assert h["pgvector_ok"] is True
            assert h["redis_ok"] is True
            assert h["checkpointer_ok"] is True

            # Pause at real Postgres checkpoint
            res1 = await client.post(
                "/chat",
                json={
                    "message": "How do Postgres pgvector and Redis work together?",
                    "thread_id": "live-int-thread-1",
                    "session_id": "live-int-sess",
                    "require_human_review": True,
                    "use_cache": False,
                },
            )
            assert res1.status_code == 200
            assert res1.json()["status"] == "awaiting_review"
            assert res1.json()["checkpoint_id"] is not None

            # Resume from real Postgres checkpoint
            res2 = await client.post(
                "/chat/resume",
                json={
                    "thread_id": "live-int-thread-1",
                    "session_id": "live-int-sess",
                    "approved": True,
                    "reviewer_note": "Live Postgres checkpoint verified",
                },
            )
            assert res2.status_code == 200
            assert res2.json()["status"] == "completed"
    finally:
        await container.shutdown()
