"""Redis Fast State layer: TTL cache, rate limiting, session state, and budget counters."""

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

import redis.asyncio as redis_async


@dataclass(slots=True)
class RateLimitResult:
    """Decision returned by the Redis sliding-window rate limiter."""

    allowed: bool
    limit: int
    remaining: int
    reset_epoch: int


class FastStateStore(Protocol):
    """Protocol for Redis fast state operations."""

    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    async def health_check(self) -> bool: ...
    async def get_cached_response(self, cache_key: str) -> dict[str, Any] | None: ...
    async def set_cached_response(
        self, cache_key: str, payload: dict[str, Any], ttl_seconds: int
    ) -> None: ...
    async def check_rate_limit(
        self, client_key: str, limit: int, window_seconds: int
    ) -> RateLimitResult: ...
    async def get_session(self, session_id: str) -> dict[str, Any]: ...
    async def update_session(
        self, session_id: str, updates: dict[str, Any], ttl_seconds: int
    ) -> dict[str, Any]: ...
    async def get_budget_spend(self, session_id: str) -> tuple[float, float]: ...
    async def add_budget_spend(self, session_id: str, cost_usd: float) -> tuple[float, float]: ...


def build_cache_key(
    message: str,
    corpus_version: int,
    model_tier: str,
    provider_preference: str,
    top_k: int,
) -> str:
    """Deterministic SHA-256 key for TTL response caching."""
    normalized = " ".join(message.lower().split())
    raw = f"v{corpus_version}|{model_tier}|{provider_preference}|{top_k}|{normalized}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"cache:chat:{digest}"


def _today_key() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class RedisFastStateStore:
    """Production Redis client for TTL caching, rate limits, sessions, and budget counters."""

    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url
        self.client: redis_async.Redis | None = None

    async def initialize(self) -> None:
        self.client = redis_async.from_url(
            self.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        await self.client.ping()

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    async def health_check(self) -> bool:
        if self.client is None:
            return False
        try:
            return bool(await self.client.ping())
        except Exception:
            return False

    async def get_cached_response(self, cache_key: str) -> dict[str, Any] | None:
        assert self.client is not None
        raw = await self.client.get(cache_key)
        if raw is None:
            return None
        return dict(json.loads(raw))

    async def set_cached_response(
        self, cache_key: str, payload: dict[str, Any], ttl_seconds: int
    ) -> None:
        assert self.client is not None
        await self.client.set(cache_key, json.dumps(payload), ex=ttl_seconds)

    async def check_rate_limit(
        self, client_key: str, limit: int, window_seconds: int
    ) -> RateLimitResult:
        assert self.client is not None
        now = time.time()
        cutoff = now - window_seconds
        reset_epoch = int(now) + window_seconds
        key = f"ratelimit:sw:{client_key}"

        async with self.client.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(key, "-inf", cutoff)
            pipe.zcard(key)
            _, current_count = await pipe.execute()

        current = int(current_count)
        if current >= limit:
            return RateLimitResult(
                allowed=False,
                limit=limit,
                remaining=0,
                reset_epoch=reset_epoch,
            )

        member = f"{now}:{uuid4().hex[:8]}"
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.zadd(key, {member: now})
            pipe.expire(key, window_seconds + 2)
            await pipe.execute()

        return RateLimitResult(
            allowed=True,
            limit=limit,
            remaining=max(0, limit - (current + 1)),
            reset_epoch=reset_epoch,
        )

    async def get_session(self, session_id: str) -> dict[str, Any]:
        assert self.client is not None
        raw = await self.client.get(f"session:{session_id}")
        if raw is None:
            return {"session_id": session_id, "turns": 0, "threads": []}
        return dict(json.loads(raw))

    async def update_session(
        self, session_id: str, updates: dict[str, Any], ttl_seconds: int
    ) -> dict[str, Any]:
        assert self.client is not None
        current = await self.get_session(session_id)
        current.update(updates)
        await self.client.set(
            f"session:{session_id}",
            json.dumps(current),
            ex=ttl_seconds,
        )
        return current

    async def get_budget_spend(self, session_id: str) -> tuple[float, float]:
        assert self.client is not None
        s_key = f"budget:session:{session_id}"
        d_key = f"budget:daily:{_today_key()}"
        s_val, d_val = await self.client.mget(s_key, d_key)
        return float(s_val or 0.0), float(d_val or 0.0)

    async def add_budget_spend(self, session_id: str, cost_usd: float) -> tuple[float, float]:
        assert self.client is not None
        s_key = f"budget:session:{session_id}"
        d_key = f"budget:daily:{_today_key()}"
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.incrbyfloat(s_key, cost_usd)
            pipe.expire(s_key, 86400)
            pipe.incrbyfloat(d_key, cost_usd)
            pipe.expire(d_key, 172800)
            s_total, _, d_total, _ = await pipe.execute()
        return round(float(s_total), 6), round(float(d_total), 6)


class InMemoryFastStateStore:
    """In-memory FastStateStore for unit tests and offline CI runs."""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._rate_windows: dict[str, deque[float]] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._session_spend: dict[str, float] = {}
        self._daily_spend: dict[str, float] = {}

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def health_check(self) -> bool:
        return True

    async def get_cached_response(self, cache_key: str) -> dict[str, Any] | None:
        entry = self._cache.get(cache_key)
        if entry is None:
            return None
        expires_at, payload = entry
        if time.time() > expires_at:
            self._cache.pop(cache_key, None)
            return None
        return dict(payload)

    async def set_cached_response(
        self, cache_key: str, payload: dict[str, Any], ttl_seconds: int
    ) -> None:
        self._cache[cache_key] = (time.time() + ttl_seconds, dict(payload))

    async def check_rate_limit(
        self, client_key: str, limit: int, window_seconds: int
    ) -> RateLimitResult:
        now = time.time()
        cutoff = now - window_seconds
        reset_epoch = int(now) + window_seconds
        dq = self._rate_windows.setdefault(client_key, deque())
        while dq and dq[0] <= cutoff:
            dq.popleft()

        if len(dq) >= limit:
            return RateLimitResult(
                allowed=False,
                limit=limit,
                remaining=0,
                reset_epoch=reset_epoch,
            )

        dq.append(now)
        return RateLimitResult(
            allowed=True,
            limit=limit,
            remaining=max(0, limit - len(dq)),
            reset_epoch=reset_epoch,
        )

    async def get_session(self, session_id: str) -> dict[str, Any]:
        return dict(
            self._sessions.get(
                session_id,
                {"session_id": session_id, "turns": 0, "threads": []},
            )
        )

    async def update_session(
        self, session_id: str, updates: dict[str, Any], ttl_seconds: int
    ) -> dict[str, Any]:
        _ = ttl_seconds
        current = await self.get_session(session_id)
        current.update(updates)
        self._sessions[session_id] = current
        return dict(current)

    async def get_budget_spend(self, session_id: str) -> tuple[float, float]:
        return (
            round(self._session_spend.get(session_id, 0.0), 6),
            round(self._daily_spend.get(_today_key(), 0.0), 6),
        )

    async def add_budget_spend(self, session_id: str, cost_usd: float) -> tuple[float, float]:
        s_total = round(self._session_spend.get(session_id, 0.0) + cost_usd, 6)
        d_total = round(self._daily_spend.get(_today_key(), 0.0) + cost_usd, 6)
        self._session_spend[session_id] = s_total
        self._daily_spend[_today_key()] = d_total
        return s_total, d_total
