"""Durable Data layer backed by Postgres + pgvector (plus in-memory test double)."""

import math
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from agent_system.contracts.schemas import (
    DocumentSummary,
    SearchResult,
    SpanRecord,
    TraceDetail,
    TraceSummary,
)


class DurableStore(Protocol):
    """System-of-record interface for documents, pgvector retrieval, conversations, traces, and budgets."""

    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    async def health_check(self) -> tuple[bool, bool]: ...
    async def get_corpus_version(self) -> int: ...
    async def ingest_document(
        self,
        title: str,
        source: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: dict[str, Any],
    ) -> tuple[DocumentSummary, int]: ...
    async def list_documents(self) -> list[DocumentSummary]: ...
    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[SearchResult]: ...
    async def append_message(
        self, thread_id: str, session_id: str, role: str, content: str
    ) -> None: ...
    async def get_thread_messages(self, thread_id: str) -> list[dict[str, Any]]: ...
    async def save_trace(self, trace: TraceSummary, spans: list[SpanRecord]) -> None: ...
    async def list_traces(self, limit: int = 30) -> list[TraceSummary]: ...
    async def get_trace_detail(self, trace_id: str) -> TraceDetail | None: ...
    async def record_budget_ledger(
        self,
        session_id: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None: ...
    async def get_counts(self) -> tuple[int, int, int]: ...


class PostgresStore:
    """Async PostgreSQL + pgvector system of record."""

    def __init__(self, dsn: str, embedding_dim: int = 384) -> None:
        self.dsn = dsn
        self.embedding_dim = embedding_dim
        self.pool: AsyncConnectionPool | None = None

    async def _configure_connection(self, conn: Any) -> None:
        await register_vector_async(conn)

    async def initialize(self) -> None:
        # Bootstrap extension on a single connection so pool vector registration succeeds on fresh DBs.
        async with await AsyncConnection.connect(self.dsn, autocommit=True) as boot_conn:
            await boot_conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        self.pool = AsyncConnectionPool(
            conninfo=self.dsn,
            min_size=1,
            max_size=10,
            open=False,
            configure=self._configure_connection,
            kwargs={"row_factory": dict_row, "autocommit": True},
        )
        await self.pool.open(wait=True)

        async with self.pool.connection() as conn:
            schema_sql = """
                CREATE TABLE IF NOT EXISTS system_meta (
                    key TEXT PRIMARY KEY,
                    value BIGINT NOT NULL
                );
                INSERT INTO system_meta (key, value)
                VALUES ('corpus_version', 1)
                ON CONFLICT (key) DO NOTHING;

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    embedding vector(__DIM__) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding
                    ON document_chunks USING hnsw (embedding vector_cosine_ops);

                CREATE TABLE IF NOT EXISTS conversations (
                    thread_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES conversations(thread_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS observability_traces (
                    trace_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider_used TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    span_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS observability_spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL REFERENCES observability_traces(trace_id) ON DELETE CASCADE,
                    parent_span_id TEXT,
                    layer TEXT NOT NULL,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    attributes JSONB NOT NULL DEFAULT '{}'::jsonb,
                    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS budget_ledger (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """.replace("__DIM__", str(int(self.embedding_dim)))
            await conn.execute(schema_sql)

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    async def health_check(self) -> tuple[bool, bool]:
        if self.pool is None:
            return False, False
        try:
            async with self.pool.connection() as conn:
                await conn.execute("SELECT 1;")
                cur = await conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') AS has_vec;"
                )
                row = await cur.fetchone()
                return True, bool(row and row["has_vec"])
        except Exception:
            return False, False

    async def get_corpus_version(self) -> int:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            cur = await conn.execute("SELECT value FROM system_meta WHERE key = 'corpus_version';")
            row = await cur.fetchone()
            return int(row["value"]) if row else 1

    async def ingest_document(
        self,
        title: str,
        source: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: dict[str, Any],
    ) -> tuple[DocumentSummary, int]:
        assert self.pool is not None
        doc_id = f"doc-{uuid4().hex[:12]}"
        now = datetime.now(UTC)

        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO documents (id, title, source, chunk_count, metadata, created_at)
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                (doc_id, title, source, len(chunks), Jsonb(metadata), now),
            )
            for idx, (content, emb) in enumerate(zip(chunks, embeddings, strict=True)):
                chunk_id = f"chk-{uuid4().hex[:12]}"
                await conn.execute(
                    """
                    INSERT INTO document_chunks (
                        id, document_id, chunk_index, content, metadata, embedding, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        chunk_id,
                        doc_id,
                        idx,
                        content,
                        Jsonb({"title": title, "source": source, **metadata}),
                        Vector(emb),
                        now,
                    ),
                )
            cur = await conn.execute(
                """
                UPDATE system_meta
                SET value = value + 1
                WHERE key = 'corpus_version'
                RETURNING value;
                """
            )
            ver_row = await cur.fetchone()
            corpus_version = int(ver_row["value"]) if ver_row else 1

        summary = DocumentSummary(
            id=doc_id,
            title=title,
            source=source,
            chunk_count=len(chunks),
            metadata=metadata,
            created_at=now,
        )
        return summary, corpus_version

    async def list_documents(self) -> list[DocumentSummary]:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, title, source, chunk_count, metadata, created_at
                FROM documents
                ORDER BY created_at DESC;
                """
            )
            rows = await cur.fetchall()
        return [DocumentSummary(**row) for row in rows]

    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        assert self.pool is not None
        vec = Vector(query_embedding)
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    d.title AS document_title,
                    d.source,
                    c.chunk_index,
                    c.content,
                    GREATEST(0.0, LEAST(1.0, 1.0 - (c.embedding <=> %s))) AS score
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.embedding <=> %s ASC
                LIMIT %s;
                """,
                (vec, vec, top_k),
            )
            rows = await cur.fetchall()
        results = [SearchResult(**row) for row in rows]
        return [r for r in results if r.score >= min_score]

    async def append_message(
        self, thread_id: str, session_id: str, role: str, content: str
    ) -> None:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO conversations (thread_id, session_id)
                VALUES (%s, %s)
                ON CONFLICT (thread_id)
                DO UPDATE SET updated_at = NOW();
                """,
                (thread_id, session_id),
            )
            await conn.execute(
                """
                INSERT INTO conversation_messages (id, thread_id, role, content)
                VALUES (%s, %s, %s, %s);
                """,
                (f"msg-{uuid4().hex[:12]}", thread_id, role, content),
            )

    async def get_thread_messages(self, thread_id: str) -> list[dict[str, Any]]:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, role, content, created_at
                FROM conversation_messages
                WHERE thread_id = %s
                ORDER BY created_at ASC;
                """,
                (thread_id,),
            )
            rows = await cur.fetchall()
        return [
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]

    async def save_trace(self, trace: TraceSummary, spans: list[SpanRecord]) -> None:
        assert self.pool is not None
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO observability_traces (
                    trace_id, request_id, thread_id, session_id, query, status,
                    provider_used, model_used, cache_hit, total_tokens, cost_usd,
                    latency_ms, span_count, error_message, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (trace_id) DO NOTHING;
                """,
                (
                    trace.trace_id,
                    trace.request_id,
                    trace.thread_id,
                    trace.session_id,
                    trace.query,
                    trace.status,
                    trace.provider_used,
                    trace.model_used,
                    trace.cache_hit,
                    trace.total_tokens,
                    trace.cost_usd,
                    trace.latency_ms,
                    trace.span_count,
                    trace.error_message,
                    trace.created_at,
                ),
            )
            for span in spans:
                await conn.execute(
                    """
                    INSERT INTO observability_spans (
                        span_id, trace_id, parent_span_id, layer, name, status,
                        duration_ms, attributes, started_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (span_id) DO NOTHING;
                    """,
                    (
                        span.span_id,
                        span.trace_id,
                        span.parent_span_id,
                        span.layer,
                        span.name,
                        span.status,
                        span.duration_ms,
                        Jsonb(span.attributes),
                        span.started_at,
                    ),
                )

    async def list_traces(self, limit: int = 30) -> list[TraceSummary]:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT
                    trace_id, request_id, thread_id, session_id, query, status,
                    provider_used, model_used, cache_hit, total_tokens, cost_usd,
                    latency_ms, span_count, error_message, created_at
                FROM observability_traces
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (limit,),
            )
            rows = await cur.fetchall()
        return [TraceSummary(**row) for row in rows]

    async def get_trace_detail(self, trace_id: str) -> TraceDetail | None:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT
                    trace_id, request_id, thread_id, session_id, query, status,
                    provider_used, model_used, cache_hit, total_tokens, cost_usd,
                    latency_ms, span_count, error_message, created_at
                FROM observability_traces
                WHERE trace_id = %s;
                """,
                (trace_id,),
            )
            trace_row = await cur.fetchone()
            if not trace_row:
                return None

            span_cur = await conn.execute(
                """
                SELECT
                    span_id, trace_id, parent_span_id, layer, name, status,
                    duration_ms, attributes, started_at
                FROM observability_spans
                WHERE trace_id = %s
                ORDER BY started_at ASC;
                """,
                (trace_id,),
            )
            span_rows = await span_cur.fetchall()

        return TraceDetail(
            trace=TraceSummary(**trace_row),
            spans=[SpanRecord(**s) for s in span_rows],
        )

    async def record_budget_ledger(
        self,
        session_id: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO budget_ledger (
                    id, session_id, provider, model, prompt_tokens, completion_tokens, cost_usd
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    f"bdg-{uuid4().hex[:12]}",
                    session_id,
                    provider,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                ),
            )

    async def get_counts(self) -> tuple[int, int, int]:
        assert self.pool is not None
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM documents) AS docs,
                    (SELECT COUNT(*) FROM document_chunks) AS chunks,
                    (SELECT COUNT(*) FROM observability_traces) AS traces;
                """
            )
            row = await cur.fetchone()
        if not row:
            return 0, 0, 0
        return int(row["docs"]), int(row["chunks"]), int(row["traces"])


class InMemoryDurableStore:
    """In-memory DurableStore for unit, API, and offline CI tests without Postgres."""

    def __init__(self) -> None:
        self._corpus_version = 1
        self._documents: list[DocumentSummary] = []
        self._chunks: list[dict[str, Any]] = []
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._traces: list[TraceSummary] = []
        self._spans: dict[str, list[SpanRecord]] = {}
        self._ledger: list[dict[str, Any]] = []

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def health_check(self) -> tuple[bool, bool]:
        return True, True

    async def get_corpus_version(self) -> int:
        return self._corpus_version

    async def ingest_document(
        self,
        title: str,
        source: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: dict[str, Any],
    ) -> tuple[DocumentSummary, int]:
        doc_id = f"doc-{uuid4().hex[:12]}"
        now = datetime.now(UTC)
        summary = DocumentSummary(
            id=doc_id,
            title=title,
            source=source,
            chunk_count=len(chunks),
            metadata=metadata,
            created_at=now,
        )
        self._documents.insert(0, summary)
        for idx, (content, emb) in enumerate(zip(chunks, embeddings, strict=True)):
            self._chunks.append(
                {
                    "chunk_id": f"chk-{uuid4().hex[:12]}",
                    "document_id": doc_id,
                    "document_title": title,
                    "source": source,
                    "chunk_index": idx,
                    "content": content,
                    "embedding": emb,
                }
            )
        self._corpus_version += 1
        return summary, self._corpus_version

    async def list_documents(self) -> list[DocumentSummary]:
        return list(self._documents)

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (na * nb)))

    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        scored = [
            SearchResult(
                chunk_id=c["chunk_id"],
                document_id=c["document_id"],
                document_title=c["document_title"],
                source=c["source"],
                chunk_index=c["chunk_index"],
                content=c["content"],
                score=self._cosine(query_embedding, c["embedding"]),
            )
            for c in self._chunks
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return [r for r in scored[:top_k] if r.score >= min_score]

    async def append_message(
        self, thread_id: str, session_id: str, role: str, content: str
    ) -> None:
        _ = session_id
        self._messages.setdefault(thread_id, []).append(
            {
                "id": f"msg-{uuid4().hex[:12]}",
                "role": role,
                "content": content,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

    async def get_thread_messages(self, thread_id: str) -> list[dict[str, Any]]:
        return list(self._messages.get(thread_id, []))

    async def save_trace(self, trace: TraceSummary, spans: list[SpanRecord]) -> None:
        self._traces.insert(0, trace)
        self._spans[trace.trace_id] = list(spans)

    async def list_traces(self, limit: int = 30) -> list[TraceSummary]:
        return self._traces[:limit]

    async def get_trace_detail(self, trace_id: str) -> TraceDetail | None:
        for t in self._traces:
            if t.trace_id == trace_id:
                return TraceDetail(trace=t, spans=self._spans.get(trace_id, []))
        return None

    async def record_budget_ledger(
        self,
        session_id: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        self._ledger.append(
            {
                "session_id": session_id,
                "provider": provider,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost_usd,
            }
        )

    async def get_counts(self) -> tuple[int, int, int]:
        return len(self._documents), len(self._chunks), len(self._traces)
