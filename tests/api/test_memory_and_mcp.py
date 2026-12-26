"""Tests for Week 10 cross-conversation user memory and Week 11 MCPServer in production-ai-agent."""

import json

import httpx


async def test_cross_conversation_memory_across_threads(api_client: httpx.AsyncClient) -> None:
    # Thread 1: user stores a cross-conversation preference
    r1 = await api_client.post(
        "/chat",
        json={
            "message": "Remember I prefer concise bullet points. Explain Redis caching.",
            "thread_id": "thread-mem-1",
            "session_id": "sess-alice",
            "user_id": "alice",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["user_memories"]

    # Thread 2: separate thread for the same user automatically applies stored memory
    r2 = await api_client.post(
        "/chat",
        json={
            "message": "How does LangGraph checkpointing work?",
            "thread_id": "thread-mem-2",
            "session_id": "sess-alice-new",
            "user_id": "alice",
        },
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["user_memories"]
    assert "Applied User Memory" in body2["answer"]

    # Separate user bob has no memory leakage
    r3 = await api_client.post(
        "/chat",
        json={
            "message": "How does LangGraph checkpointing work?",
            "thread_id": "thread-bob",
            "session_id": "sess-bob",
            "user_id": "bob",
        },
    )
    assert r3.status_code == 200
    assert r3.json()["user_memories"] == []
    assert "Applied User Memory" not in r3.json()["answer"]


async def test_memories_and_mcp_manifest_endpoints(
    api_client: httpx.AsyncClient,
    offline_container,
) -> None:
    create = await api_client.post(
        "/memories",
        json={
            "user_id": "tarun",
            "memory_type": "semantic",
            "key": "focus",
            "content": "production AI systems",
        },
    )
    assert create.status_code == 201
    listed = await api_client.get("/memories/tarun")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    manifest = await api_client.get("/mcp/manifest")
    assert manifest.status_code == 200
    tool_names = {t["name"] for t in manifest.json()["tools"]}
    assert {
        "rag_search",
        "safe_calculator",
        "architecture_inspector",
        "save_user_memory",
        "get_user_memories",
    }.issubset(tool_names)

    calc_res = await offline_container.mcp_server.call_tool(
        "safe_calculator",
        {"expression": "12 * 100"},
    )
    parsed = json.loads(calc_res.content[0].text)
    assert "1,200" in parsed["result"]
