"""Deterministic tools invoked by the LangGraph Agent Core."""

import ast
import operator
import re
import time
from typing import Any

from agent_system.contracts.schemas import ToolCallRecord

_ALLOWED_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_LAYER_CATALOG: dict[str, str] = {
    "start local": "Python script / Jupyter notebook calling the LLM SDK directly before production wrappers.",
    "service edge": "Uvicorn ASGI server + async FastAPI HTTP boundary exposing POST /chat and concurrent I/O.",
    "contracts": "In-process Pydantic v2 validation for requests, settings, citations, and serialized responses.",
    "agent core": "LangGraph StateGraph orchestrating routing, adaptive RAG, tools, and durable checkpoints.",
    "durable data": "PostgreSQL + pgvector storing documents, embeddings, conversations, checkpoints, and traces.",
    "fast state": "Redis storing TTL response cache, fixed/sliding rate limits, ephemeral sessions, and spend counters.",
    "model access": "LiteLLM unified single route across OpenAI, Anthropic, and Other models with retries and budgets.",
    "observability": "Out-of-band non-blocking telemetry emitting spans, tokens, latency, and errors to Langfuse / Opik.",
    "quality / ci": "Offline gate running uv lock/sync, Ruff lint/format, Pytest unit/API suites, and RAG evals.",
}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        return float(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return float(_ALLOWED_UNARYOPS[type(node.op)](_safe_eval_node(node.operand)))
    raise ValueError("Unsupported arithmetic expression")


def safe_calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions using AST parsing."""
    cleaned = re.sub(r"[^0-9+\-*/().%\s]", "", expression).strip()
    if not cleaned or not re.search(r"\d", cleaned):
        return "No valid arithmetic expression detected."
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _safe_eval_node(tree)
        if value.is_integer():
            return f"{cleaned} = {int(value):,}"
        return f"{cleaned} = {value:,.6g}"
    except Exception as exc:
        return f"Calculation could not be evaluated ({exc})."


def execute_calculator_tool(query: str) -> ToolCallRecord:
    """Run safe arithmetic calculation tool and capture duration."""
    started = time.perf_counter()
    expr_match = re.findall(r"[0-9]+(?:\.[0-9]+)?(?:\s*[+\-*/%]\s*[0-9]+(?:\.[0-9]+)?)+", query)
    expression = expr_match[0] if expr_match else query
    result = safe_calculate(expression)
    return ToolCallRecord(
        tool_name="safe_calculator",
        arguments={"expression": expression.strip()},
        result=result,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )


def execute_architecture_lookup_tool(query: str) -> ToolCallRecord:
    """Inspect architectural role of matched layers from the production AI agent blueprint."""
    started = time.perf_counter()
    q_lower = query.lower()
    matches = [
        f"{name.upper()}: {desc}"
        for name, desc in _LAYER_CATALOG.items()
        if any(word in q_lower for word in name.split())
        or (
            name == "durable data"
            and any(k in q_lower for k in ("postgres", "pgvector", "database"))
        )
        or (
            name == "fast state"
            and any(k in q_lower for k in ("redis", "cache", "rate limit", "ttl"))
        )
        or (
            name == "model access"
            and any(k in q_lower for k in ("litellm", "openai", "anthropic", "budget"))
        )
        or (
            name == "observability"
            and any(k in q_lower for k in ("langfuse", "opik", "trace", "span"))
        )
        or (name == "service edge" and any(k in q_lower for k in ("fastapi", "uvicorn", "asgi")))
        or (name == "contracts" and "pydantic" in q_lower)
        or (name == "agent core" and "langgraph" in q_lower)
        or (name == "quality / ci" and any(k in q_lower for k in ("pytest", "ruff", "uv", "eval")))
    ]
    result = " | ".join(matches) if matches else "All 9 layers active in runtime pipeline."
    return ToolCallRecord(
        tool_name="architecture_inspector",
        arguments={"query": query},
        result=result,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
