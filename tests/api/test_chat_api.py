"""API tests for POST /chat, caching, rate limiting, budgets, and LangGraph checkpoint resume."""

import httpx

from agent_system.api.deps import AppContainer


async def test_chat_miss_then_cache_hit_and_trace_recorded(
    api_client: httpx.AsyncClient,
) -> None:
    payload = {
        "message": "How do Uvicorn, FastAPI, and Pydantic work together?",
        "thread_id": "api-thread-1",
        "session_id": "api-sess-1",
        "use_cache": True,
    }
    first = await api_client.post("/chat", json=payload)
    assert first.status_code == 200
    d1 = first.json()
    assert d1["status"] == "completed"
    assert d1["cache_hit"] is False
    assert len(d1["citations"]) >= 1
    assert "X-RateLimit-Remaining" in first.headers

    second = await api_client.post("/chat", json=payload)
    assert second.status_code == 200
    d2 = second.json()
    assert d2["cache_hit"] is True
    assert d2["answer"] == d1["answer"]
    assert d2["usage"]["total_tokens"] == 0

    trace_res = await api_client.get(f"/traces/{d1['trace_id']}")
    assert trace_res.status_code == 200
    detail = trace_res.json()
    assert detail["trace"]["trace_id"] == d1["trace_id"]
    assert len(detail["spans"]) >= 4


async def test_human_review_checkpoint_pause_and_resume(
    api_client: httpx.AsyncClient,
) -> None:
    res = await api_client.post(
        "/chat",
        json={
            "message": "Approve production deploy checklist for LangGraph.",
            "thread_id": "review-thread-1",
            "session_id": "review-sess-1",
            "require_human_review": True,
            "use_cache": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "awaiting_review"
    assert data["review_prompt"] is not None

    thread_state = await api_client.get("/chat/threads/review-thread-1")
    assert thread_state.status_code == 200
    assert thread_state.json()["awaiting_review"] is True

    resumed = await api_client.post(
        "/chat/resume",
        json={
            "thread_id": "review-thread-1",
            "session_id": "review-sess-1",
            "approved": True,
            "reviewer_note": "Verified by QA",
            "edited_answer": "Approved and verified production checklist.",
        },
    )
    assert resumed.status_code == 200
    res_data = resumed.json()
    assert res_data["status"] == "completed"
    assert res_data["answer"] == "Approved and verified production checklist."

    after_state = await api_client.get("/chat/threads/review-thread-1")
    assert after_state.json()["awaiting_review"] is False


async def test_rate_limit_returns_429(
    api_client: httpx.AsyncClient,
    offline_container: AppContainer,
) -> None:
    offline_container.settings.rate_limit_requests = 2
    for _ in range(2):
        ok_res = await api_client.post(
            "/chat",
            json={"message": "Explain Redis TTL cache", "session_id": "rl-sess"},
        )
        assert ok_res.status_code == 200

    blocked = await api_client.post(
        "/chat",
        json={"message": "Explain Redis TTL cache", "session_id": "rl-sess"},
    )
    assert blocked.status_code == 429


async def test_budget_exceeded_returns_402(
    api_client: httpx.AsyncClient,
    offline_container: AppContainer,
) -> None:
    await offline_container.fast_state.add_budget_spend("expensive-sess", 1.0)
    res = await api_client.post(
        "/chat",
        json={
            "message": "Explain LiteLLM budget controls",
            "session_id": "expensive-sess",
            "use_cache": False,
        },
    )
    assert res.status_code == 402
