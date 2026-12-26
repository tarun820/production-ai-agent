"""Strict Pydantic v2 schemas for the CONTRACTS layer."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

ModelTier = Literal["fast", "balanced", "reasoning"]
ProviderRoute = Literal["auto", "openai", "anthropic", "other", "demo"]
ChatStatus = Literal["completed", "awaiting_review", "rejected", "error"]
LayerStatus = Literal["ok", "hit", "miss", "paused", "skipped", "error"]


class LayerEvent(BaseModel):
    """Telemetry record describing how a single request crossed an architectural layer."""

    layer: str
    component: str
    status: LayerStatus = "ok"
    latency_ms: float = 0.0
    detail: str = ""


class Citation(BaseModel):
    """Grounded citation pointing to a chunk retrieved from Postgres + pgvector."""

    chunk_id: str
    document_id: str
    document_title: str
    source: str
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str


class ToolCallRecord(BaseModel):
    """Record of an executed agent tool call inside LangGraph."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str
    duration_ms: float = Field(default=0.0, ge=0.0)


class UsageMetrics(BaseModel):
    """Token and USD cost metrics returned by LiteLLM model access."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class UserMemoryRecord(BaseModel):
    """Durable cross-conversation memory record scoped by user_id."""

    memory_id: str
    user_id: str
    memory_type: Literal["semantic", "episodic", "procedural"] = "semantic"
    key: str
    content: str
    source_thread_id: str
    created_at: datetime


class UserMemoryCreateRequest(BaseModel):
    """Payload to explicitly store a cross-conversation user memory."""

    user_id: str = Field(min_length=1, max_length=128)
    memory_type: Literal["semantic", "episodic", "procedural"] = "semantic"
    key: str = Field(min_length=1, max_length=128)
    content: str = Field(min_length=2, max_length=1000)
    source_thread_id: str = "manual"


class ChatRequest(BaseModel):
    """Incoming POST /chat payload validated at the FastAPI boundary."""

    message: str = Field(min_length=1, max_length=4000, description="User query or instruction.")
    thread_id: str = Field(
        default_factory=lambda: f"thread-{uuid4().hex[:10]}",
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9._-]+$",
    )
    session_id: str = Field(
        default="default-session",
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9._-]+$",
    )
    user_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9._-]+$",
        description="Optional cross-conversation user identifier (defaults to session_id).",
    )
    model_tier: ModelTier = "balanced"
    provider_preference: ProviderRoute = "auto"
    use_cache: bool = True
    require_human_review: bool = False
    top_k: int = Field(default=4, ge=1, le=12)

    @field_validator("message")
    @classmethod
    def strip_and_validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must not be blank or whitespace-only")
        return cleaned


class ReviewDecisionRequest(BaseModel):
    """Human-in-the-loop checkpoint resume payload for POST /chat/resume."""

    thread_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9._-]+$")
    session_id: str = Field(default="default-session", min_length=1, max_length=128)
    approved: bool
    reviewer_note: str = Field(default="", max_length=1000)
    edited_answer: str | None = Field(default=None, max_length=8000)

    @field_validator("reviewer_note")
    @classmethod
    def strip_note(cls, value: str) -> str:
        return value.strip()


class ChatResponse(BaseModel):
    """Serialized response emitted by POST /chat and POST /chat/resume."""

    request_id: str
    thread_id: str
    session_id: str
    checkpoint_id: str | None = None
    status: ChatStatus
    route_taken: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    user_memories: list[UserMemoryRecord] = Field(default_factory=list)
    cache_hit: bool = False
    provider_used: str
    model_used: str
    usage: UsageMetrics
    budget_remaining_usd: float = Field(ge=0.0)
    trace_id: str
    latency_ms: float = Field(ge=0.0)
    review_prompt: str | None = None
    layer_events: list[LayerEvent] = Field(default_factory=list)


class DocumentIngestRequest(BaseModel):
    """Request contract for ingesting knowledge documents into Postgres + pgvector."""

    title: str = Field(min_length=1, max_length=256)
    source: str = Field(default="manual-upload", min_length=1, max_length=256)
    content: str = Field(min_length=1, max_length=200_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int = Field(default=480, ge=120, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=400)

    @field_validator("title", "source", "content")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be empty")
        return cleaned

    @model_validator(mode="after")
    def validate_chunk_window(self) -> "DocumentIngestRequest":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class DocumentSummary(BaseModel):
    """Stored document record summary."""

    id: str
    title: str
    source: str
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class DocumentIngestResponse(BaseModel):
    """Response returned after chunking, embedding, and storing a document."""

    document: DocumentSummary
    chunks_indexed: int
    embedding_dim: int
    corpus_version: int


class SearchRequest(BaseModel):
    """Vector similarity search request against pgvector."""

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SearchResult(BaseModel):
    """Ranked semantic search hit."""

    chunk_id: str
    document_id: str
    document_title: str
    source: str
    chunk_index: int
    content: str
    score: float


class ThreadStateResponse(BaseModel):
    """Inspectable LangGraph checkpoint and durable conversation state."""

    thread_id: str
    checkpoint_id: str | None = None
    awaiting_review: bool = False
    pending_draft: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)


class SpanRecord(BaseModel):
    """Single out-of-band observability span."""

    span_id: str
    trace_id: str
    parent_span_id: str | None = None
    layer: str
    name: str
    status: Literal["ok", "error", "paused"] = "ok"
    duration_ms: float = Field(ge=0.0)
    attributes: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TraceSummary(BaseModel):
    """Summary of an out-of-band execution trace."""

    trace_id: str
    request_id: str
    thread_id: str
    session_id: str
    query: str
    status: str
    provider_used: str
    model_used: str
    cache_hit: bool
    total_tokens: int
    cost_usd: float
    latency_ms: float
    span_count: int
    error_message: str | None = None
    created_at: datetime


class TraceDetail(BaseModel):
    """Full trace including nested spans."""

    trace: TraceSummary
    spans: list[SpanRecord] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    """Single offline AI evaluation benchmark case."""

    case_id: str
    question: str
    expected_keywords: list[str]
    retrieval_hit: bool
    keyword_recall: float = Field(ge=0.0, le=1.0)
    citation_grounded: bool
    passed: bool
    latency_ms: float
    answer_preview: str


class EvalSuiteReport(BaseModel):
    """Aggregate report from offline AI evaluation gate."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_keyword_recall: float
    avg_latency_ms: float
    results: list[EvalCaseResult]


class HealthResponse(BaseModel):
    """Liveness and dependency readiness summary."""

    status: Literal["ok", "degraded"]
    postgres_ok: bool
    pgvector_ok: bool
    redis_ok: bool
    checkpointer_ok: bool
    llm_mode: str
    available_providers: list[str]


class ArchitectureStatusResponse(BaseModel):
    """Live telemetry summary mapped across all 9 architecture layers."""

    documents_count: int
    chunks_count: int
    traces_count: int
    corpus_version: int
    session_spend_usd: float
    session_budget_usd: float
    daily_spend_usd: float
    daily_budget_usd: float
    available_providers: list[str]
    observability_sinks: list[str]
