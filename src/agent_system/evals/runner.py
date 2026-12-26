"""Offline AI Evaluation Gate for RAG retrieval, citation grounding, and refusal behavior."""

import asyncio
import time
from dataclasses import dataclass

from agent_system.agent.graph import AgentRuntime
from agent_system.config import Settings
from agent_system.contracts.schemas import EvalCaseResult, EvalSuiteReport
from agent_system.data.chunker import chunk_text
from agent_system.data.embeddings import LocalSemanticEmbedder
from agent_system.data.knowledge_seed import DEFAULT_KNOWLEDGE_DOCS
from agent_system.data.postgres import DurableStore, InMemoryDurableStore
from agent_system.llm.gateway import ModelGateway
from agent_system.state.redis_store import InMemoryFastStateStore


@dataclass(frozen=True, slots=True)
class GoldenEvalCase:
    """Single golden test case for the offline evaluation suite."""

    case_id: str
    question: str
    expected_keywords: list[str]
    expect_citations: bool = True


GOLDEN_EVAL_CASES: list[GoldenEvalCase] = [
    GoldenEvalCase(
        case_id="eval-service-edge",
        question="How do Uvicorn, FastAPI, and Pydantic work together at the service edge?",
        expected_keywords=["uvicorn", "fastapi", "pydantic", "async"],
        expect_citations=True,
    ),
    GoldenEvalCase(
        case_id="eval-langgraph-checkpoints",
        question="Why does LangGraph use checkpoints and interrupt for human review?",
        expected_keywords=["langgraph", "checkpoint", "interrupt", "postgres"],
        expect_citations=True,
    ),
    GoldenEvalCase(
        case_id="eval-postgres-redis",
        question="What is the difference between Postgres pgvector and Redis in this stack?",
        expected_keywords=["pgvector", "redis", "ttl", "similarity"],
        expect_citations=True,
    ),
    GoldenEvalCase(
        case_id="eval-litellm-observability",
        question="How does LiteLLM govern model routing and how does out-of-band tracing work?",
        expected_keywords=["litellm", "budget", "langfuse", "opik"],
        expect_citations=True,
    ),
    GoldenEvalCase(
        case_id="eval-quality-ci",
        question="How do uv, Ruff, Pytest, and AI evaluations work in the quality gate?",
        expected_keywords=["uv", "ruff", "pytest", "evaluation"],
        expect_citations=True,
    ),
    GoldenEvalCase(
        case_id="eval-out-of-domain",
        question="What was the winning recipe for sourdough croissants in 1892?",
        expected_keywords=["could not find", "indexed", "knowledge"],
        expect_citations=False,
    ),
]


async def run_offline_eval_suite(
    runtime: AgentRuntime | None = None,
    durable_store: DurableStore | None = None,
) -> EvalSuiteReport:
    """Execute golden RAG evaluation cases against either the live runtime or an isolated offline store."""
    if runtime is None or durable_store is None:
        settings = Settings(llm_mode="demo", embedding_provider="local")
        mem_store = InMemoryDurableStore()
        mem_redis = InMemoryFastStateStore()
        embedder = LocalSemanticEmbedder(dim=settings.embedding_dim)
        for doc in DEFAULT_KNOWLEDGE_DOCS:
            chunks = chunk_text(doc["content"])
            vecs = await embedder.embed_texts(chunks)
            await mem_store.ingest_document(
                title=doc["title"],
                source=doc["source"],
                chunks=chunks,
                embeddings=vecs,
                metadata=doc["metadata"],
            )
        gateway = ModelGateway(settings=settings, fast_state=mem_redis, durable_store=mem_store)
        runtime = AgentRuntime(
            durable_store=mem_store,
            embedder=embedder,
            model_gateway=gateway,
        )
        durable_store = mem_store

    results: list[EvalCaseResult] = []
    for idx, case in enumerate(GOLDEN_EVAL_CASES):
        started = time.perf_counter()
        output, _, _ = await runtime.run_chat(
            {
                "request_id": f"eval-req-{idx}",
                "thread_id": f"eval-thread-{case.case_id}",
                "session_id": "eval-runner",
                "query": case.question,
                "top_k": 3,
                "model_tier": "fast",
                "provider_preference": "demo",
                "require_human_review": False,
                "history": [],
            }
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        answer = str(output.get("final_answer", ""))
        answer_lower = answer.lower()
        citations = output.get("citations", [])

        hits = sum(1 for kw in case.expected_keywords if kw in answer_lower)
        recall = round(hits / max(1, len(case.expected_keywords)), 3)
        retrieval_hit = len(citations) > 0 if case.expect_citations else True
        citation_grounded = ("[" in answer and "]" in answer) if case.expect_citations else True
        passed = recall >= 0.5 and retrieval_hit and citation_grounded

        results.append(
            EvalCaseResult(
                case_id=case.case_id,
                question=case.question,
                expected_keywords=case.expected_keywords,
                retrieval_hit=retrieval_hit,
                keyword_recall=recall,
                citation_grounded=citation_grounded,
                passed=passed,
                latency_ms=elapsed_ms,
                answer_preview=answer[:220],
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    avg_recall = round(sum(r.keyword_recall for r in results) / max(1, total), 3)
    avg_latency = round(sum(r.latency_ms for r in results) / max(1, total), 2)

    return EvalSuiteReport(
        total_cases=total,
        passed_cases=passed_count,
        pass_rate=round(passed_count / max(1, total), 3),
        avg_keyword_recall=avg_recall,
        avg_latency_ms=avg_latency,
        results=results,
    )


def main() -> None:
    report = asyncio.run(run_offline_eval_suite())
    print(
        f"Eval Gate: {report.passed_cases}/{report.total_cases} passed "
        f"(pass_rate={report.pass_rate:.1%}, avg_recall={report.avg_keyword_recall:.2f}, "
        f"avg_latency={report.avg_latency_ms:.2f}ms)"
    )
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        print(
            f"  [{status}] {item.case_id}: recall={item.keyword_recall:.2f} ({item.latency_ms}ms)"
        )
    if report.passed_cases < report.total_cases:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
