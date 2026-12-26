"""Unit tests for Redis Fast State caching, TTL, rate limiting, and budget tracking."""

import asyncio

from agent_system.state.redis_store import InMemoryFastStateStore, build_cache_key


def test_cache_key_normalizes_whitespace_and_tracks_corpus_version() -> None:
    k1 = build_cache_key("  How   does Redis work? ", 1, "balanced", "auto", 4)
    k2 = build_cache_key("how does redis work?", 1, "balanced", "auto", 4)
    k3 = build_cache_key("how does redis work?", 2, "balanced", "auto", 4)
    assert k1 == k2
    assert k1 != k3


async def test_cache_ttl_and_rate_limiter_enforced() -> None:
    store = InMemoryFastStateStore()
    await store.set_cached_response("k1", {"answer": "cached"}, ttl_seconds=1)
    assert await store.get_cached_response("k1") == {"answer": "cached"}
    await asyncio.sleep(1.05)
    assert await store.get_cached_response("k1") is None

    r1 = await store.check_rate_limit("sess-a", limit=2, window_seconds=60)
    r2 = await store.check_rate_limit("sess-a", limit=2, window_seconds=60)
    r3 = await store.check_rate_limit("sess-a", limit=2, window_seconds=60)
    assert r1.allowed is True and r1.remaining == 1
    assert r2.allowed is True and r2.remaining == 0
    assert r3.allowed is False and r3.remaining == 0
