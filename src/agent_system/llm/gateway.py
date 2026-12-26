"""Governed LiteLLM Model Access layer: ONE ROUTE across OpenAI, Anthropic, and Other."""

import asyncio
import math
import re
import time
from dataclasses import dataclass
from typing import Any

import litellm

from agent_system.config import Settings
from agent_system.contracts.schemas import (
    Citation,
    ModelTier,
    ProviderRoute,
    ToolCallRecord,
    UsageMetrics,
)
from agent_system.data.postgres import DurableStore
from agent_system.state.redis_store import FastStateStore


class BudgetExceededError(RuntimeError):
    """Raised when session or daily USD spend hits the configured ceiling."""


@dataclass(slots=True)
class LLMResult:
    """Normalized completion payload returned by ModelGateway."""

    content: str
    provider_used: str
    model_used: str
    usage: UsageMetrics
    latency_ms: float
    attempts: int


# Conservative fallback pricing ($ per 1M tokens) when provider cost metadata is absent
_FALLBACK_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "demo/grounded-synthesizer-v1": (0.02, 0.06),
}

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


class ModelGateway:
    """Single governed LiteLLM route handling routing, retries, provider fallbacks, and budgets."""

    def __init__(
        self,
        settings: Settings,
        fast_state: FastStateStore,
        durable_store: DurableStore,
    ) -> None:
        self.settings = settings
        self.fast_state = fast_state
        self.durable_store = durable_store
        litellm.suppress_debug_info = True

    def resolve_route_candidates(
        self,
        model_tier: ModelTier,
        provider_preference: ProviderRoute,
    ) -> list[tuple[str, str]]:
        """Build ordered (provider, model_name) fallback chain."""
        tier_models: dict[str, dict[ModelTier, str]] = {
            "openai": {
                "fast": self.settings.primary_openai_model,
                "balanced": self.settings.primary_openai_model,
                "reasoning": "gpt-4o",
            },
            "anthropic": {
                "fast": self.settings.fallback_anthropic_model,
                "balanced": self.settings.fallback_anthropic_model,
                "reasoning": "claude-3-7-sonnet-latest",
            },
            "other": {
                "fast": self.settings.other_provider_model,
                "balanced": self.settings.other_provider_model,
                "reasoning": self.settings.other_provider_model,
            },
        }

        if self.settings.llm_mode == "demo" or provider_preference == "demo":
            return [("demo", "demo/grounded-synthesizer-v1")]

        available = set(self.settings.available_providers())
        order = ["openai", "anthropic", "other"]
        if provider_preference in ("openai", "anthropic", "other"):
            order = [provider_preference, *[p for p in order if p != provider_preference]]

        candidates: list[tuple[str, str]] = []
        for provider in order:
            if provider in available:
                candidates.append((provider, tier_models[provider][model_tier]))

        if self.settings.llm_mode == "auto":
            candidates.append(("demo", "demo/grounded-synthesizer-v1"))
        elif not candidates:
            raise RuntimeError(
                "LLM_MODE is set to 'live' but no provider API keys (OPENAI_API_KEY, "
                "ANTHROPIC_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY) are configured."
            )

        return candidates

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, math.ceil(len(text) / 4))

    @staticmethod
    def compute_cost_usd(
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        raw_response: Any = None,
    ) -> float:
        if raw_response is not None:
            try:
                cost = float(litellm.completion_cost(completion_response=raw_response))
                if cost >= 0.0:
                    return round(cost, 6)
            except Exception:
                pass
        in_price, out_price = _FALLBACK_PRICING_PER_1M.get(model, (0.20, 0.80))
        cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
        return round(cost, 6)

    async def check_budget(self, session_id: str) -> float:
        """Verify session & daily USD budgets; returns remaining session budget."""
        session_spend, daily_spend = await self.fast_state.get_budget_spend(session_id)
        if session_spend >= self.settings.session_budget_usd:
            raise BudgetExceededError(
                f"Session budget exceeded (${session_spend:.4f} / ${self.settings.session_budget_usd:.2f})."
            )
        if daily_spend >= self.settings.daily_budget_usd:
            raise BudgetExceededError(
                f"Daily budget exceeded (${daily_spend:.4f} / ${self.settings.daily_budget_usd:.2f})."
            )
        return round(max(0.0, self.settings.session_budget_usd - session_spend), 6)

    async def generate(
        self,
        *,
        session_id: str,
        query: str,
        citations: list[Citation],
        tool_calls: list[ToolCallRecord],
        history: list[dict[str, Any]],
        model_tier: ModelTier,
        provider_preference: ProviderRoute,
        user_memories: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        """Execute a governed LLM completion with budget enforcement, retries, and fallback."""
        await self.check_budget(session_id)
        candidates = self.resolve_route_candidates(model_tier, provider_preference)
        messages = self._build_messages(
            query, citations, tool_calls, history, user_memories=user_memories
        )

        started = time.perf_counter()
        total_attempts = 0
        last_error: Exception | None = None

        for provider, model in candidates:
            if provider == "demo":
                answer = self._synthesize_grounded_demo(
                    query, citations, tool_calls, user_memories=user_memories
                )
                prompt_tokens = self.estimate_tokens(" ".join(m["content"] for m in messages))
                completion_tokens = self.estimate_tokens(answer)
                cost_usd = self.compute_cost_usd(model, prompt_tokens, completion_tokens)
                usage = UsageMetrics(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    cost_usd=cost_usd,
                )
                await self._record_usage(session_id, provider, model, usage)
                return LLMResult(
                    content=answer,
                    provider_used=provider,
                    model_used=model,
                    usage=usage,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    attempts=total_attempts + 1,
                )

            api_key = self._api_key_for_provider(provider)
            for attempt in range(self.settings.max_retries + 1):
                total_attempts += 1
                try:
                    response = await litellm.acompletion(
                        model=model,
                        messages=messages,
                        api_key=api_key,
                        temperature=0.2,
                        timeout=30.0,
                    )
                    text = (
                        response.choices[0].message.content or "No content returned by model."
                    ).strip()
                    raw_usage = getattr(response, "usage", None)
                    prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
                    if prompt_tokens == 0:
                        prompt_tokens = self.estimate_tokens(
                            " ".join(m["content"] for m in messages)
                        )
                    if completion_tokens == 0:
                        completion_tokens = self.estimate_tokens(text)

                    cost_usd = self.compute_cost_usd(
                        model, prompt_tokens, completion_tokens, raw_response=response
                    )
                    usage = UsageMetrics(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                        cost_usd=cost_usd,
                    )
                    await self._record_usage(session_id, provider, model, usage)
                    return LLMResult(
                        content=text,
                        provider_used=provider,
                        model_used=model,
                        usage=usage,
                        latency_ms=round((time.perf_counter() - started) * 1000, 2),
                        attempts=total_attempts,
                    )
                except Exception as exc:
                    last_error = exc
                    if attempt < self.settings.max_retries:
                        await asyncio.sleep(0.25 * (2**attempt))

        raise RuntimeError(f"All LiteLLM routes failed: {last_error}")

    def _api_key_for_provider(self, provider: str) -> str | None:
        if provider == "openai":
            return self.settings.openai_api_key
        if provider == "anthropic":
            return self.settings.anthropic_api_key
        if provider == "other":
            return self.settings.openrouter_api_key or self.settings.gemini_api_key
        return None

    async def _record_usage(
        self,
        session_id: str,
        provider: str,
        model: str,
        usage: UsageMetrics,
    ) -> None:
        await self.fast_state.add_budget_spend(session_id, usage.cost_usd)
        await self.durable_store.record_budget_ledger(
            session_id=session_id,
            provider=provider,
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=usage.cost_usd,
        )

    @staticmethod
    def _build_messages(
        query: str,
        citations: list[Citation],
        tool_calls: list[ToolCallRecord],
        history: list[dict[str, Any]],
        user_memories: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, str]]:
        context_blocks: list[str] = []
        for idx, c in enumerate(citations, start=1):
            context_blocks.append(
                f"[{idx}] {c.document_title} (source={c.source}, score={c.score:.2f}):\n{c.excerpt}"
            )
        tool_blocks = [f"- Tool `{t.tool_name}`({t.arguments}) => {t.result}" for t in tool_calls]
        memory_blocks = [
            f"- ({m.get('memory_type', 'semantic')}/{m.get('key', 'note')}): {m.get('content', '')}"
            for m in (user_memories or [])
        ]

        system_prompt = (
            "You are a Production AI Knowledge Assistant. Answer accurately using the retrieved "
            "knowledge chunks and tool outputs below. Cite evidence inline using [1], [2], etc. "
            "Respect the user's cross-conversation memory preferences when present. "
            "If the retrieved knowledge does not contain enough evidence to answer, clearly state "
            "that the indexed knowledge base does not cover that topic."
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for item in history[-6:]:
            role = item.get("role", "user")
            content = item.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        augmented_user = f"Question: {query}\n"
        if memory_blocks:
            augmented_user += "\nCross-Conversation User Memory:\n" + "\n".join(memory_blocks)
        if context_blocks:
            augmented_user += "\nRetrieved Knowledge (Postgres + pgvector):\n" + "\n\n".join(
                context_blocks
            )
        if tool_blocks:
            augmented_user += "\n\nTool Execution Results:\n" + "\n".join(tool_blocks)

        messages.append({"role": "user", "content": augmented_user})
        return messages

    @staticmethod
    def _synthesize_grounded_demo(
        query: str,
        citations: list[Citation],
        tool_calls: list[ToolCallRecord],
        user_memories: list[dict[str, Any]] | None = None,
    ) -> str:
        """Deterministic, evidence-grounded synthesis used when running offline/without API keys."""
        q_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9_]+", query.lower())
            if tok not in _STOPWORDS and len(tok) > 2
        }

        sections: list[str] = []
        if user_memories:
            mem_summary = "; ".join(
                f"{m.get('key', 'note')}={m.get('content', '')}" for m in user_memories[:3]
            )
            sections.append(f"**Applied User Memory**: {mem_summary}")
        if tool_calls:
            tool_lines = [f"- **{tc.tool_name}**: {tc.result}" for tc in tool_calls]
            sections.append("**Tool Execution Summary**\n" + "\n".join(tool_lines))

        def _count_token_matches(excerpt_tokens: set[str]) -> int:
            matches = 0
            for qt in q_tokens:
                if qt in excerpt_tokens or (
                    len(qt) >= 5
                    and any(
                        len(et) >= 5 and (et.startswith(qt) or qt.startswith(et))
                        for et in excerpt_tokens
                    )
                ):
                    matches += 1
            return matches

        relevant_citations: list[tuple[int, Citation]] = []
        for idx, c in enumerate(citations, start=1):
            excerpt_tokens = set(re.findall(r"[a-z0-9_]+", c.excerpt.lower()))
            overlap_count = _count_token_matches(excerpt_tokens)
            if (overlap_count >= 2 and c.score >= 0.12) or (overlap_count >= 1 and c.score >= 0.22):
                relevant_citations.append((idx, c))

        if relevant_citations:
            # Rank sentences inside retrieved excerpts by query overlap
            bullets: list[str] = []
            seen_sentences: set[str] = set()
            for idx, citation in relevant_citations[:3]:
                sentences = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+|\n+", citation.excerpt)
                    if len(s.strip()) > 20
                ]
                scored_sentences: list[tuple[int, str]] = []
                for sent in sentences:
                    sent_tokens = set(re.findall(r"[a-z0-9_]+", sent.lower()))
                    overlap = _count_token_matches(sent_tokens)
                    scored_sentences.append((overlap, sent))
                scored_sentences.sort(key=lambda pair: pair[0], reverse=True)
                best_sent = scored_sentences[0][1] if scored_sentences else citation.excerpt[:260]
                if best_sent not in seen_sentences:
                    seen_sentences.add(best_sent)
                    bullets.append(f"- {best_sent} [{idx}]")

            if bullets:
                sections.append(
                    "Based on the retrieved knowledge in **Postgres + pgvector**:\n"
                    + "\n".join(bullets)
                )
                ref_list = ", ".join(
                    f"[{idx}] {c.document_title}" for idx, c in relevant_citations[:3]
                )
                sections.append(f"**Sources**: {ref_list}")
        elif not tool_calls:
            return (
                "I could not find grounded evidence in the indexed pgvector knowledge base for "
                f'"{query}". Ingest a relevant document via `POST /documents/ingest` or ask about '
                "the production AI agent stack (FastAPI, Pydantic, LangGraph, Postgres + pgvector, "
                "Redis, LiteLLM, Langfuse/Opik, Pytest/uv/Ruff)."
            )

        return "\n\n".join(sections)
