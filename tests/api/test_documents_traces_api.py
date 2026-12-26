"""API tests for document ingestion, vector search, traces, evals, health, and web client."""

import httpx


async def test_document_ingest_search_and_cache_invalidation(
    api_client: httpx.AsyncClient,
) -> None:
    ingest = await api_client.post(
        "/documents/ingest",
        json={
            "title": "Custom Runbook: Circuit Breakers",
            "source": "runbooks/circuit-breakers.md",
            "content": (
                "Circuit breakers trip when upstream LiteLLM providers fail repeatedly, "
                "preventing cascading latency across Uvicorn workers."
            ),
        },
    )
    assert ingest.status_code == 200
    body = ingest.json()
    assert body["chunks_indexed"] >= 1
    assert body["embedding_dim"] == 384
    assert body["corpus_version"] >= 2

    docs = await api_client.get("/documents")
    assert docs.status_code == 200
    assert any(d["title"] == "Custom Runbook: Circuit Breakers" for d in docs.json())

    search = await api_client.post(
        "/documents/search",
        json={"query": "circuit breakers upstream LiteLLM fail", "top_k": 3},
    )
    assert search.status_code == 200
    hits = search.json()
    assert len(hits) >= 1
    assert hits[0]["document_title"] == "Custom Runbook: Circuit Breakers"


async def test_health_metrics_evals_and_static_client(api_client: httpx.AsyncClient) -> None:
    health = await api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    metrics = await api_client.get("/metrics/architecture")
    assert metrics.status_code == 200
    assert metrics.json()["documents_count"] >= 5

    evals = await api_client.post("/evals/run")
    assert evals.status_code == 200
    report = evals.json()
    assert report["passed_cases"] == report["total_cases"]

    root = await api_client.get("/")
    assert root.status_code == 200
    assert "Production AI Agent Runtime" in root.text
