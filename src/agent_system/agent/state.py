"""Typed shared state definition for the LangGraph Agent Core."""

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed and checkpointed across LangGraph nodes."""

    request_id: str
    thread_id: str
    session_id: str
    query: str
    rewritten_query: str
    route: str
    top_k: int
    model_tier: str
    provider_preference: str
    require_human_review: bool

    retrieved_docs: list[dict[str, Any]]
    relevance_grade: str
    retrieval_attempts: int

    tool_calls: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    user_memories: list[dict[str, Any]]
    history: list[dict[str, Any]]

    draft_answer: str
    review_status: str
    reviewer_note: str
    final_answer: str

    provider_used: str
    model_used: str
    usage: dict[str, Any]
    layer_events: list[dict[str, Any]]
    span_records: list[dict[str, Any]]
