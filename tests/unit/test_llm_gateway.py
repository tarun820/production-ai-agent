"""Unit tests for LiteLLM governed ModelGateway and deterministic tools."""

import pytest

from agent_system.agent.tools import safe_calculate
from agent_system.config import Settings
from agent_system.data.postgres import InMemoryDurableStore
from agent_system.llm.gateway import BudgetExceededError, ModelGateway
from agent_system.state.redis_store import InMemoryFastStateStore


def test_route_resolution_respects_preference_and_auto_fallback() -> None:
    settings = Settings(
        llm_mode="auto",
        openai_api_key="sk-test-openai",
        anthropic_api_key="sk-test-anthropic",
    )
    gateway = ModelGateway(
        settings=settings,
        fast_state=InMemoryFastStateStore(),
        durable_store=InMemoryDurableStore(),
    )
    chain = gateway.resolve_route_candidates("reasoning", "anthropic")
    assert chain[0] == ("anthropic", "claude-3-7-sonnet-latest")
    assert chain[1] == ("openai", "gpt-4o")
    assert chain[-1][0] == "demo"


async def test_budget_exceeded_blocks_generation() -> None:
    settings = Settings(llm_mode="demo", session_budget_usd=0.05, daily_budget_usd=1.0)
    fast_state = InMemoryFastStateStore()
    durable = InMemoryDurableStore()
    gateway = ModelGateway(settings=settings, fast_state=fast_state, durable_store=durable)

    await fast_state.add_budget_spend("sess-budget", 0.06)
    with pytest.raises(BudgetExceededError):
        await gateway.check_budget("sess-budget")


def test_safe_calculator_tool_handles_valid_and_unsafe_inputs() -> None:
    assert "3,000,000" in safe_calculate("2500 * 1200")
    assert "No valid arithmetic" in safe_calculate("__import__('os').system('ls')")
