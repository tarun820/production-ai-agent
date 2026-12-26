"""START LOCAL baseline: direct Python -> SDK -> LLM provider script before production layers."""

import os

import litellm


def ask_local_llm(prompt: str) -> str:
    """Minimal local Python SDK call to an LLM provider (or offline echo when no key is set)."""
    if os.getenv("OPENAI_API_KEY"):
        resp = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        return str(resp.choices[0].message.content)
    if os.getenv("ANTHROPIC_API_KEY"):
        resp = litellm.completion(
            model="claude-3-5-haiku-latest",
            messages=[{"role": "user", "content": prompt}],
        )
        return str(resp.choices[0].message.content)
    return (
        "[START LOCAL offline demo] No OPENAI_API_KEY or ANTHROPIC_API_KEY set. "
        f"Received prompt: {prompt!r}. Next step: wrap this call with FastAPI, Pydantic, "
        "LangGraph, Postgres + pgvector, Redis, LiteLLM budgets, and Langfuse/Opik."
    )


if __name__ == "__main__":
    answer = ask_local_llm("Why do we add engineering layers around an LLM call?")
    print(answer)
