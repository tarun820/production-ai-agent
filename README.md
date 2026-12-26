# Production AI Agent System

Full-stack reference implementation of the **Production AI Agent Architecture** across all 9 layers:

| Layer | Role | Implementation |
|---|---|---|
| **START LOCAL** | Minimal Python / notebook baseline calling an LLM SDK | [`notebooks/01_start_local.ipynb`](notebooks/01_start_local.ipynb), [`scripts/start_local.py`](scripts/start_local.py) |
| **SERVICE EDGE** | Async ASGI HTTP entry (`POST /chat`, `/chat/resume`, `/documents`, `/traces`, `/evals`) + Web Client | [`src/agent_system/main.py`](src/agent_system/main.py), [`src/agent_system/api/routes.py`](src/agent_system/api/routes.py) |
| **CONTRACTS** | In-process Pydantic v2 request validation, response serialization, and runtime settings | [`src/agent_system/contracts/schemas.py`](src/agent_system/contracts/schemas.py), [`src/agent_system/config.py`](src/agent_system/config.py) |
| **AGENT CORE** | Stateful `LangGraph` workflow with intent routing, adaptive RAG grading/rewriting, deterministic tools, and `interrupt()` human-review checkpoints | [`src/agent_system/agent/graph.py`](src/agent_system/agent/graph.py), [`src/agent_system/agent/tools.py`](src/agent_system/agent/tools.py) |
| **DURABLE DATA** | `PostgreSQL + pgvector` (`HNSW` cosine similarity search, chunked embeddings, conversations, `AsyncPostgresSaver` checkpoints, trace sink, budget ledger) | [`src/agent_system/data/postgres.py`](src/agent_system/data/postgres.py), [`src/agent_system/data/embeddings.py`](src/agent_system/data/embeddings.py) |
| **FAST STATE** | `Redis` TTL response caching (corpus-versioned), sliding-window ZSET rate limiting (`HTTP 429`), session state, and spend counters | [`src/agent_system/state/redis_store.py`](src/agent_system/state/redis_store.py) |
| **MODEL ACCESS** | Governed `LiteLLM` single-route gateway (`OpenAI` \| `Anthropic` \| `Other`) with retries, fallbacks, USD budgets (`HTTP 402`), and grounded offline demo mode | [`src/agent_system/llm/gateway.py`](src/agent_system/llm/gateway.py) |
| **OBSERVABILITY** | Non-blocking out-of-band async queue emitting spans, token usage, latency, and errors to `Langfuse`, `Opik`, and Postgres | [`src/agent_system/observability/telemetry.py`](src/agent_system/observability/telemetry.py) |
| **QUALITY / CI** | Offline gate with `uv` (`uv.lock`), `Ruff` lint/format, `Pytest` unit/API/integration tests, and golden RAG evaluations | [`tests/`](tests/), [`src/agent_system/evals/runner.py`](src/agent_system/evals/runner.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

## Quick Start

### Option A: Docker Only (zero Python/DB installs required)

```bash
cp .env.example .env   # optional — defaults work out of the box
docker compose --profile full up --build
```

Then open `http://localhost:8000` in your browser.

### Option B: Docker Databases + Local `uv` Dev Server

```bash
cp .env.example .env
docker compose up -d postgres redis
uv sync --all-groups
uv run python scripts/seed_knowledge.py
uv run uvicorn agent_system.main:app --host 0.0.0.0 --port 8000 --reload
```

## Optional Live Providers & External Observability

Leave API keys blank in `.env` to run immediately with the built-in grounded synthesizer, 384-d local semantic embedder, and Postgres trace inspector. Set any of the following in `.env` to enable live external routing/tracing:

- **Model Access (LiteLLM)**: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`
- **Observability**: `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` (and optional `LANGFUSE_HOST`), `OPIK_API_KEY` (and optional `OPIK_WORKSPACE`)

## Quality & Evaluation Gate

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not integration"   # Offline CI gate
uv run pytest                        # Full suite including live Postgres + Redis
uv run python -m agent_system.evals.runner
```
