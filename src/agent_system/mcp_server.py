"""Week 11 Model Context Protocol (MCP) Server for Production AI Agent System."""

import json

from mcp.server.mcpserver import MCPServer

from agent_system.agent.tools import (
    execute_architecture_lookup_tool,
    execute_calculator_tool,
)
from agent_system.data.embeddings import Embedder, LocalSemanticEmbedder
from agent_system.data.postgres import DurableStore, InMemoryDurableStore
from agent_system.memory.long_term import LongTermUserMemoryStore


def create_agent_mcp_server(
    *,
    durable_store: DurableStore | None = None,
    embedder: Embedder | None = None,
    memory_store: LongTermUserMemoryStore | None = None,
) -> MCPServer:
    """Create an MCPServer exposing RAG search, tools, and user memory."""
    store = durable_store or InMemoryDurableStore()
    emb = embedder or LocalSemanticEmbedder()
    mem = memory_store or LongTermUserMemoryStore()

    mcp = MCPServer("production-ai-agent")

    @mcp.tool()
    async def rag_search(query: str, top_k: int = 4) -> str:
        """Run semantic pgvector similarity search over indexed architecture knowledge."""
        vec = await emb.embed_query(query)
        hits = await store.similarity_search(query_embedding=vec, top_k=top_k, min_score=0.0)
        return json.dumps([h.model_dump() for h in hits], indent=2)

    @mcp.tool()
    def safe_calculator(expression: str) -> str:
        """Evaluate arithmetic expressions deterministically via AST parsing."""
        res = execute_calculator_tool(expression)
        return json.dumps(res.model_dump(), indent=2)

    @mcp.tool()
    def architecture_inspector(query: str) -> str:
        """Inspect the 9 architectural layers of the Production AI Agent system."""
        res = execute_architecture_lookup_tool(query)
        return json.dumps(res.model_dump(), indent=2)

    @mcp.tool()
    def save_user_memory(
        user_id: str,
        key: str,
        content: str,
        memory_type: str = "semantic",
    ) -> str:
        """Store a cross-conversation user memory record."""
        mtype = memory_type if memory_type in {"semantic", "episodic", "procedural"} else "semantic"
        rec = mem.save(
            user_id=user_id,
            memory_type=mtype,  # type: ignore[arg-type]
            key=key,
            content=content,
            source_thread_id="mcp",
        )
        return json.dumps(rec.model_dump(mode="json"), indent=2)

    @mcp.tool()
    def get_user_memories(user_id: str) -> str:
        """List stored cross-conversation memories for a user."""
        items = mem.list_for_user(user_id)
        return json.dumps([m.model_dump(mode="json") for m in items], indent=2)

    return mcp


def run_stdio() -> None:
    server = create_agent_mcp_server()
    server.run(transport="stdio")
