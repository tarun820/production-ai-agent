"""Default technical knowledge corpus seeded into Postgres + pgvector."""

from typing import Any

DEFAULT_KNOWLEDGE_DOCS: list[dict[str, Any]] = [
    {
        "title": "Service Edge & In-Process Contracts",
        "source": "architecture/01-service-edge-and-contracts.md",
        "metadata": {"layer": "SERVICE EDGE / CONTRACTS", "topic": "fastapi-uvicorn-pydantic"},
        "content": (
            "In a production AI agent system, moving beyond a local Python notebook starts at the "
            "Service Edge. Uvicorn acts as the high-performance ASGI server handling concurrent async "
            "network connections, while FastAPI exposes typed HTTP endpoints such as POST /chat. "
            "Because LLM API calls and vector database queries are I/O-bound waits, asynchronous "
            "Python (async/await) allows one worker to serve many concurrent users without blocking. "
            "Immediately inside the FastAPI boundary sits the Contracts layer powered by Pydantic. "
            "Pydantic validates incoming request payloads (enforcing bounds, stripping whitespace, "
            "and rejecting malformed inputs with HTTP 422 before spending any LLM tokens) and "
            "serializes structured responses containing citations, tool calls, token usage, and trace IDs."
        ),
    },
    {
        "title": "Agent Core: LangGraph Workflows & Durable Checkpoints",
        "source": "architecture/02-agent-core-langgraph.md",
        "metadata": {"layer": "AGENT CORE", "topic": "langgraph-stateful-runtime"},
        "content": (
            "Calling an LLM once is easy, but reliable multi-step workflows require stateful "
            "control. LangGraph models the Agent Core as a directed graph over typed shared state. "
            "Instead of hiding control flow inside unstructured loops, explicit nodes handle intent "
            "classification, semantic retrieval, relevance grading with query rewriting, tool "
            "execution, and grounded answer generation. Crucially, LangGraph supports durable "
            "checkpoints persisted in PostgreSQL (AsyncPostgresSaver). Checkpointing allows "
            "conversations to survive process restarts and enables human-in-the-loop review gates "
            "via interrupt() and Command(resume=...), pausing high-risk actions until a human "
            "approves or edits the draft response."
        ),
    },
    {
        "title": "Durable Data (Postgres + pgvector) & Fast State (Redis)",
        "source": "architecture/03-data-and-cache.md",
        "metadata": {"layer": "DURABLE DATA / FAST STATE", "topic": "postgres-pgvector-redis"},
        "content": (
            "Production AI systems separate durable system-of-record storage from ephemeral fast state. "
            "PostgreSQL with the pgvector extension serves as Durable Data: it stores structured "
            "document metadata, conversation history, LangGraph checkpoints, budget ledgers, and "
            "chunk embeddings indexed with HNSW cosine similarity (<=>) for Retrieval-Augmented "
            "Generation (RAG). Redis serves as Fast State with automatic TTL expiration: it caches "
            "repeated query responses keyed by corpus version to avoid redundant LLM calls, enforces "
            "per-client sliding/fixed-window rate limits (returning HTTP 429 when exceeded), tracks "
            "short-lived session context, and maintains atomic session and daily spend counters."
        ),
    },
    {
        "title": "Governed Model Access (LiteLLM) & Out-of-Band Observability",
        "source": "architecture/04-model-access-and-observability.md",
        "metadata": {"layer": "MODEL ACCESS / OBSERVABILITY", "topic": "litellm-langfuse-opik"},
        "content": (
            "Rather than scattering provider SDKs across business logic, Model Access routes every "
            "completion through a single governed path using LiteLLM. This ONE ROUTE abstraction "
            "supports OpenAI, Anthropic, OpenRouter/Gemini, and local models behind unified routing "
            "tiers (fast, balanced, reasoning), automatic exponential-backoff retries, cross-provider "
            "fallbacks, and strict USD session/daily budget enforcement. Out-of-band Observability "
            "with Langfuse and Opik captures traces, nested spans, token usage, latency, and errors "
            "asynchronously over a background queue so telemetry never slows down the client response."
        ),
    },
    {
        "title": "Quality, CI Offline Gate & AI Evaluations",
        "source": "architecture/05-quality-ci-and-evals.md",
        "metadata": {"layer": "QUALITY / CI", "topic": "pytest-uv-ruff-evals"},
        "content": (
            "Shipping reliable AI software requires both deterministic software checks and AI "
            "evaluations. uv locks and syncs reproducible Python 3.12 environments via uv.lock. "
            "Ruff enforces fast linting and consistent formatting before code merges. Pytest verifies "
            "API routes, Pydantic contracts, pure chunking/rate-limiting functions, and LangGraph "
            "state transitions as an offline CI gate with zero network dependencies. Finally, offline "
            "AI evaluations measure retrieval recall, citation grounding, out-of-domain refusal, and "
            "end-to-end latency against golden question datasets so prompt or retrieval changes "
            "never silently regress production quality."
        ),
    },
]
