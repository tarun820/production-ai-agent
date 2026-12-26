"""Unit tests for chunking and 384-d semantic embeddings."""

import math

from agent_system.data.chunker import chunk_text
from agent_system.data.embeddings import LocalSemanticEmbedder


def test_chunk_text_splits_long_document_with_overlap() -> None:
    paragraph = "FastAPI exposes typed endpoints over Uvicorn ASGI workers. " * 20
    chunks = chunk_text(paragraph, chunk_size=220, chunk_overlap=40)
    assert len(chunks) > 2
    assert all(len(c) <= 220 for c in chunks)


async def test_local_embedder_produces_unit_vectors_and_semantic_ranking() -> None:
    embedder = LocalSemanticEmbedder(dim=384)
    docs = [
        "PostgreSQL with pgvector stores embeddings for cosine similarity search.",
        "Redis handles rate limiting, TTL caches, and ephemeral session state.",
        "Pytest and Ruff validate software contracts inside the offline CI gate.",
    ]
    q_vec = await embedder.embed_query("pgvector cosine similarity search in PostgreSQL")
    doc_vecs = await embedder.embed_texts(docs)

    norm = math.sqrt(sum(v * v for v in q_vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)

    scores = [sum(a * b for a, b in zip(q_vec, dv, strict=True)) for dv in doc_vecs]
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
