"""Unit tests for Pydantic v2 CONTRACTS layer."""

import pytest
from pydantic import ValidationError

from agent_system.contracts.schemas import ChatRequest, DocumentIngestRequest, ReviewDecisionRequest


def test_chat_request_strips_whitespace_and_rejects_blank() -> None:
    req = ChatRequest(message="  How does LangGraph work?  ", thread_id="t-1")
    assert req.message == "How does LangGraph work?"
    assert req.top_k == 4

    with pytest.raises(ValidationError):
        ChatRequest(message="   \n\t  ")


def test_chat_request_rejects_unsafe_thread_id() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="hello", thread_id="bad thread/id!")


def test_document_ingest_validates_chunk_overlap_window() -> None:
    doc = DocumentIngestRequest(
        title="Runbook",
        content="Sample technical text.",
        chunk_size=300,
        chunk_overlap=50,
    )
    assert doc.chunk_size == 300

    with pytest.raises(ValidationError):
        DocumentIngestRequest(
            title="Invalid",
            content="Sample",
            chunk_size=200,
            chunk_overlap=200,
        )


def test_review_decision_strips_note() -> None:
    dec = ReviewDecisionRequest(thread_id="t-1", approved=True, reviewer_note="  looks good  ")
    assert dec.reviewer_note == "looks good"
