"""LangGraph Stateful Agent Runtime with Adaptive RAG, Tools, and Postgres Checkpoints."""

import re
import time
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent_system.agent.state import AgentState
from agent_system.agent.tools import (
    execute_architecture_lookup_tool,
    execute_calculator_tool,
)
from agent_system.contracts.schemas import Citation, LayerEvent, ToolCallRecord, UsageMetrics
from agent_system.data.embeddings import Embedder
from agent_system.data.postgres import DurableStore
from agent_system.llm.gateway import ModelGateway

_MATH_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s*[+\-*/]\s*\d+(?:\.\d+)?\b")
_REVIEW_KEYWORDS = (
    "approve",
    "approval",
    "publish",
    "deploy",
    "production release",
    "delete",
    "policy change",
    "human review",
)
_QUERY_EXPANSIONS = {
    "caching": "redis ttl response cache fast state",
    "cache": "redis ttl response cache fast state",
    "memory": "postgres pgvector checkpoints state",
    "database": "postgres pgvector durable data similarity search",
    "tracing": "langfuse opik observability spans latency",
    "monitoring": "langfuse opik observability traces errors",
    "routing": "litellm model access retries budgets",
    "testing": "pytest uv ruff offline gate ci evals",
}


class AgentRuntime:
    """Compiled LangGraph StateGraph backed by Postgres or Memory checkpointer."""

    def __init__(
        self,
        *,
        durable_store: DurableStore,
        embedder: Embedder,
        model_gateway: ModelGateway,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.durable_store = durable_store
        self.embedder = embedder
        self.model_gateway = model_gateway
        self.checkpointer: BaseCheckpointSaver[Any] = checkpointer or MemorySaver()
        self.graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder = StateGraph(AgentState)

        builder.add_node("classify_intent", self._classify_intent)
        builder.add_node("retrieve_knowledge", self._retrieve_knowledge)
        builder.add_node("grade_and_rewrite", self._grade_and_rewrite)
        builder.add_node("execute_tools", self._execute_tools)
        builder.add_node("generate_answer", self._generate_answer)
        builder.add_node("human_review_gate", self._human_review_gate)

        builder.add_edge(START, "classify_intent")
        builder.add_edge("classify_intent", "retrieve_knowledge")
        builder.add_edge("retrieve_knowledge", "grade_and_rewrite")
        builder.add_conditional_edges(
            "grade_and_rewrite",
            self._route_after_grading,
            {
                "retry_retrieve": "retrieve_knowledge",
                "tools": "execute_tools",
                "generate": "generate_answer",
            },
        )
        builder.add_edge("execute_tools", "generate_answer")
        builder.add_conditional_edges(
            "generate_answer",
            self._route_after_generation,
            {
                "review": "human_review_gate",
                "done": END,
            },
        )
        builder.add_edge("human_review_gate", END)

        return builder.compile(checkpointer=self.checkpointer)

    async def _classify_intent(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        query = state["query"]
        q_lower = query.lower()

        has_math = bool(_MATH_PATTERN.search(query)) or any(
            w in q_lower for w in ("calculate", "compute", "multiply", "sum of")
        )
        has_arch = any(
            w in q_lower
            for w in (
                "layer",
                "architecture",
                "stack",
                "fastapi",
                "uvicorn",
                "pydantic",
                "langgraph",
                "pgvector",
                "redis",
                "litellm",
                "langfuse",
                "opik",
                "pytest",
                "ruff",
            )
        )
        if has_math and has_arch:
            route = "rag_with_tool"
        elif has_math:
            route = "tool"
        elif has_arch:
            route = "rag_with_tool"
        else:
            route = "rag"

        needs_review = bool(state.get("require_human_review")) or any(
            kw in q_lower for kw in _REVIEW_KEYWORDS
        )
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        events = list(state.get("layer_events", []))
        events.append(
            LayerEvent(
                layer="AGENT CORE",
                component="LangGraph.classify_intent",
                status="ok",
                latency_ms=elapsed,
                detail=f"route={route}, require_review={needs_review}",
            ).model_dump()
        )
        spans = list(state.get("span_records", []))
        spans.append(
            {
                "layer": "AGENT CORE",
                "name": "langgraph.classify_intent",
                "duration_ms": elapsed,
                "status": "ok",
                "attributes": {"route": route, "require_review": needs_review},
            }
        )
        return {
            "route": route,
            "rewritten_query": query,
            "retrieval_attempts": 0,
            "require_human_review": needs_review,
            "layer_events": events,
            "span_records": spans,
        }

    async def _retrieve_knowledge(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        active_query = state.get("rewritten_query") or state["query"]
        top_k = int(state.get("top_k", 4))
        attempts = int(state.get("retrieval_attempts", 0)) + 1

        query_vec = await self.embedder.embed_query(active_query)
        results = await self.durable_store.similarity_search(
            query_embedding=query_vec,
            top_k=top_k,
            min_score=0.0,
        )

        citations = [
            Citation(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_title=r.document_title,
                source=r.source,
                score=round(r.score, 4),
                excerpt=r.content,
            ).model_dump()
            for r in results
        ]
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        top_score = results[0].score if results else 0.0

        events = list(state.get("layer_events", []))
        events.append(
            LayerEvent(
                layer="DURABLE DATA",
                component="Postgres + pgvector",
                status="hit" if results else "miss",
                latency_ms=elapsed,
                detail=f"attempt={attempts}, hits={len(results)}, top_score={top_score:.3f}",
            ).model_dump()
        )
        spans = list(state.get("span_records", []))
        spans.append(
            {
                "layer": "DURABLE DATA",
                "name": "pgvector.similarity_search",
                "duration_ms": elapsed,
                "status": "ok",
                "attributes": {
                    "attempt": attempts,
                    "hits": len(results),
                    "top_score": round(top_score, 4),
                },
            }
        )
        return {
            "retrieval_attempts": attempts,
            "retrieved_docs": [r.model_dump() for r in results],
            "citations": citations,
            "layer_events": events,
            "span_records": spans,
        }

    async def _grade_and_rewrite(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        docs = state.get("retrieved_docs", [])
        attempts = int(state.get("retrieval_attempts", 1))
        top_score = float(docs[0]["score"]) if docs else 0.0

        rewritten = state.get("rewritten_query") or state["query"]
        grade = "sufficient" if (top_score >= 0.16 or attempts >= 2) else "rewrite"

        if grade == "rewrite":
            extra_terms = [
                expansion
                for keyword, expansion in _QUERY_EXPANSIONS.items()
                if keyword in rewritten.lower()
            ]
            if extra_terms:
                rewritten = f"{rewritten} {' '.join(extra_terms)}"
            else:
                # No meaningful expansion available; stop retrying unnecessarily
                grade = "sufficient"

        elapsed = round((time.perf_counter() - started) * 1000, 2)
        spans = list(state.get("span_records", []))
        spans.append(
            {
                "layer": "AGENT CORE",
                "name": "langgraph.grade_and_rewrite",
                "duration_ms": elapsed,
                "status": "ok",
                "attributes": {"grade": grade, "top_score": round(top_score, 4)},
            }
        )
        return {
            "relevance_grade": grade,
            "rewritten_query": rewritten,
            "span_records": spans,
        }

    @staticmethod
    def _route_after_grading(state: AgentState) -> str:
        if (
            state.get("relevance_grade") == "rewrite"
            and int(state.get("retrieval_attempts", 1)) < 2
        ):
            return "retry_retrieve"
        if state.get("route") in ("tool", "rag_with_tool"):
            return "tools"
        return "generate"

    async def _execute_tools(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        query = state["query"]
        calls: list[ToolCallRecord] = []

        if _MATH_PATTERN.search(query) or any(
            w in query.lower() for w in ("calculate", "compute", "multiply", "sum of")
        ):
            calls.append(execute_calculator_tool(query))
        if state.get("route") == "rag_with_tool":
            calls.append(execute_architecture_lookup_tool(query))

        elapsed = round((time.perf_counter() - started) * 1000, 2)
        events = list(state.get("layer_events", []))
        events.append(
            LayerEvent(
                layer="AGENT CORE",
                component="LangGraph.execute_tools",
                status="ok",
                latency_ms=elapsed,
                detail=", ".join(c.tool_name for c in calls) or "no tools triggered",
            ).model_dump()
        )
        spans = list(state.get("span_records", []))
        spans.append(
            {
                "layer": "AGENT CORE",
                "name": "langgraph.execute_tools",
                "duration_ms": elapsed,
                "status": "ok",
                "attributes": {"tools": [c.tool_name for c in calls]},
            }
        )
        return {
            "tool_calls": [c.model_dump() for c in calls],
            "layer_events": events,
            "span_records": spans,
        }

    async def _generate_answer(self, state: AgentState) -> dict[str, Any]:
        citations = [Citation(**c) for c in state.get("citations", [])]
        tool_calls = [ToolCallRecord(**t) for t in state.get("tool_calls", [])]

        result = await self.model_gateway.generate(
            session_id=state["session_id"],
            query=state["query"],
            citations=citations,
            tool_calls=tool_calls,
            history=state.get("history", []),
            model_tier=state.get("model_tier", "balanced"),  # type: ignore[arg-type]
            provider_preference=state.get("provider_preference", "auto"),  # type: ignore[arg-type]
            user_memories=state.get("user_memories", []),
        )

        events = list(state.get("layer_events", []))
        events.append(
            LayerEvent(
                layer="MODEL ACCESS",
                component=f"LiteLLM ({result.provider_used})",
                status="ok",
                latency_ms=result.latency_ms,
                detail=(
                    f"model={result.model_used}, tokens={result.usage.total_tokens}, "
                    f"cost=${result.usage.cost_usd:.6f}, attempts={result.attempts}"
                ),
            ).model_dump()
        )
        spans = list(state.get("span_records", []))
        spans.append(
            {
                "layer": "MODEL ACCESS",
                "name": "litellm.completion",
                "duration_ms": result.latency_ms,
                "status": "ok",
                "attributes": {
                    "provider": result.provider_used,
                    "model": result.model_used,
                    "total_tokens": result.usage.total_tokens,
                    "cost_usd": result.usage.cost_usd,
                    "attempts": result.attempts,
                },
            }
        )
        return {
            "draft_answer": result.content,
            "final_answer": result.content,
            "provider_used": result.provider_used,
            "model_used": result.model_used,
            "usage": result.usage.model_dump(),
            "layer_events": events,
            "span_records": spans,
        }

    @staticmethod
    def _route_after_generation(state: AgentState) -> str:
        return "review" if state.get("require_human_review") else "done"

    async def _human_review_gate(self, state: AgentState) -> dict[str, Any]:
        decision = interrupt(
            {
                "message": "Human review required before returning response to client.",
                "draft_answer": state.get("draft_answer", ""),
                "thread_id": state["thread_id"],
            }
        )
        approved = bool(decision.get("approved", False))
        note = str(decision.get("reviewer_note", "")).strip()
        edited = decision.get("edited_answer")

        events = list(state.get("layer_events", []))
        if approved:
            final_text = str(edited).strip() if edited else state.get("draft_answer", "")
            status = "approved"
            events.append(
                LayerEvent(
                    layer="AGENT CORE",
                    component="LangGraph.human_review_gate",
                    status="ok",
                    latency_ms=0.0,
                    detail=f"approved{f' ({note})' if note else ''}",
                ).model_dump()
            )
        else:
            reason = note or "Reviewer declined to publish the generated draft."
            final_text = f"Response withheld at human-review checkpoint: {reason}"
            status = "rejected"
            events.append(
                LayerEvent(
                    layer="AGENT CORE",
                    component="LangGraph.human_review_gate",
                    status="paused",
                    latency_ms=0.0,
                    detail=f"rejected ({reason})",
                ).model_dump()
            )

        return {
            "review_status": status,
            "reviewer_note": note,
            "final_answer": final_text,
            "layer_events": events,
        }

    async def run_chat(self, initial_state: AgentState) -> tuple[dict[str, Any], str | None, bool]:
        """Invoke LangGraph workflow and detect whether execution paused on a checkpoint interrupt."""
        config = {"configurable": {"thread_id": initial_state["thread_id"]}}
        output = await self.graph.ainvoke(initial_state, config=config)
        snapshot = await self.graph.aget_state(config)
        checkpoint_id = snapshot.config.get("configurable", {}).get("checkpoint_id")
        awaiting_review = bool(snapshot.next)
        return dict(output), checkpoint_id, awaiting_review

    async def resume_chat(
        self,
        *,
        thread_id: str,
        approved: bool,
        reviewer_note: str,
        edited_answer: str | None,
    ) -> tuple[dict[str, Any], str | None]:
        """Resume a checkpointed LangGraph thread after human review."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self.graph.aget_state(config)
        if not snapshot.values:
            raise KeyError(f"No checkpoint state found for thread_id={thread_id}")

        output = await self.graph.ainvoke(
            Command(
                resume={
                    "approved": approved,
                    "reviewer_note": reviewer_note,
                    "edited_answer": edited_answer,
                }
            ),
            config=config,
        )
        updated = await self.graph.aget_state(config)
        checkpoint_id = updated.config.get("configurable", {}).get("checkpoint_id")
        return dict(output), checkpoint_id

    async def get_thread_state(self, thread_id: str) -> tuple[str | None, bool, str | None]:
        """Inspect current checkpoint state for a thread."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self.graph.aget_state(config)
        if not snapshot.values:
            return None, False, None
        checkpoint_id = snapshot.config.get("configurable", {}).get("checkpoint_id")
        awaiting = bool(snapshot.next)
        pending_draft = snapshot.values.get("draft_answer") if awaiting else None
        return checkpoint_id, awaiting, pending_draft


def build_default_usage() -> dict[str, Any]:
    return UsageMetrics().model_dump()
