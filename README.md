# Production AI Agent System

Full-stack reference implementation of a **Production AI Agent System** built from the architecture walkthrough by **Jam With AI (`@jamwithai`)**:

- **YouTube Video**: [How a Production AI Agent System Actually Works](https://youtu.be/sKzL0wSN9vQ?si=D1u384DSFKJd-G_h) (`https://www.youtube.com/watch?v=sKzL0wSN9vQ`)
- **Related Guides by Jam With AI**:
  - [20 AI Engineering Concepts Explained](https://jamwithai.substack.com/p/20-ai-engineering-concepts-explained)
  - [System Design for Engineers: All Concepts in One Place](https://jamwithai.substack.com/p/system-design-for-engineers-all-concepts)

<p align="center">
  <img src="docs/images/architecture.jpg" alt="Production AI Agent System 9-Layer Architecture" width="820" />
</p>

---

## 9-Layer Architecture Overview

| Layer | Role | Implementation |
|---|---|---|
| **1. START LOCAL** | Minimal Python / notebook baseline calling an LLM SDK | [`notebooks/01_start_local.ipynb`](notebooks/01_start_local.ipynb), [`scripts/start_local.py`](scripts/start_local.py) |
| **2. SERVICE EDGE** | Async `Uvicorn` ASGI server + `FastAPI` (`POST /chat`, `/chat/resume`, `/documents`, `/traces`, `/evals`) + Web Client UI | [`src/agent_system/main.py`](src/agent_system/main.py), [`src/agent_system/api/routes.py`](src/agent_system/api/routes.py), [`src/agent_system/static/`](src/agent_system/static/) |
| **3. CONTRACTS** | In-process `Pydantic` v2 request validation, response serialization, and runtime settings | [`src/agent_system/contracts/schemas.py`](src/agent_system/contracts/schemas.py), [`src/agent_system/config.py`](src/agent_system/config.py) |
| **4. AGENT CORE** | Stateful `LangGraph` workflow with intent routing, adaptive RAG grading/rewriting, deterministic tools, and `interrupt()` human-review checkpoints | [`src/agent_system/agent/graph.py`](src/agent_system/agent/graph.py), [`src/agent_system/agent/tools.py`](src/agent_system/agent/tools.py) |
| **5. DURABLE DATA** | `PostgreSQL + pgvector` (`HNSW` cosine similarity search, 384-d chunk embeddings, conversations, `AsyncPostgresSaver` checkpoints, trace sink, budget ledger) | [`src/agent_system/data/postgres.py`](src/agent_system/data/postgres.py), [`src/agent_system/data/embeddings.py`](src/agent_system/data/embeddings.py) |
| **6. FAST STATE** | `Redis` corpus-versioned TTL response caching, sliding-window ZSET rate limiting (`HTTP 429`), session state, and spend counters | [`src/agent_system/state/redis_store.py`](src/agent_system/state/redis_store.py) |
| **7. MODEL ACCESS** | Governed `LiteLLM` single-route gateway (`OpenAI` \| `Anthropic` \| `Other`) with retries, fallbacks, USD budgets (`HTTP 402`), and grounded offline demo mode | [`src/agent_system/llm/gateway.py`](src/agent_system/llm/gateway.py) |
| **8. OBSERVABILITY** | Non-blocking out-of-band async queue emitting spans, token usage, latency, and errors to `Langfuse`, `Opik`, and Postgres | [`src/agent_system/observability/telemetry.py`](src/agent_system/observability/telemetry.py) |
| **9. QUALITY / CI** | Offline gate with `uv` (`uv.lock`), `Ruff` lint/format, `Pytest` unit/API/integration tests, and golden RAG evaluations | [`tests/`](tests/), [`src/agent_system/evals/runner.py`](src/agent_system/evals/runner.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |
| **10. AGENT MEMORY** | Cross-conversation semantic/episodic/procedural user memory (`GET/POST /memories`, `user_id` scoping) | [`src/agent_system/memory/long_term.py`](src/agent_system/memory/long_term.py) |
| **11. MCP SERVER** | Standard Model Context Protocol (`MCPServer`) exposing `rag_search`, `safe_calculator`, `architecture_inspector`, and memory tools (`GET /mcp/manifest`, `uv run agent-mcp`) | [`src/agent_system/mcp_server.py`](src/agent_system/mcp_server.py) |

---

## Local Setup Instructions

### Option 1: Docker Only (Simplest — No Python, Postgres, or Redis Install Needed)

**Prerequisite:** Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and `git`.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/tarun820/production-ai-agent.git
   cd production-ai-agent
   ```

2. **(Optional) Configure API keys:**
   The app works immediately with zero API keys using the built-in grounded synthesizer, 384-d local semantic embedder, and Postgres trace inspector. To enable live external LLMs or tracing, copy `.env.example` to `.env` and fill in your keys:
   ```bash
   cp .env.example .env
   ```

3. **Start the entire stack (Postgres + pgvector, Redis, and FastAPI + Uvicorn):**
   ```bash
   docker compose --profile full up --build
   ```

4. **Open the application in your browser:**
   - **Web Client UI**: `http://127.0.0.1:8000`
   - **Swagger / OpenAPI Docs**: `http://127.0.0.1:8000/docs`
   - **Stop containers**: `docker compose --profile full down` (add `-v` to wipe volumes)

---

### Option 2: Docker Databases + Local `uv` Dev Server (For Editing Code & Running Tests)

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) and [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

1. **Clone the repository and create `.env`:**
   ```bash
   git clone https://github.com/tarun820/production-ai-agent.git
   cd production-ai-agent
   cp .env.example .env
   ```

2. **Start Postgres + pgvector and Redis in Docker:**
   ```bash
   docker compose up -d postgres redis
   ```

3. **Install Python 3.12 and locked dependencies with `uv`:**
   ```bash
   uv sync --all-groups
   ```

4. **Seed the default architecture knowledge base (also runs automatically on server startup):**
   ```bash
   uv run python scripts/seed_knowledge.py
   ```

5. **Run the FastAPI + Uvicorn dev server with auto-reload:**
   ```bash
   uv run uvicorn agent_system.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Open `http://127.0.0.1:8000` in your browser.

---

## Interactive Tutorial: Exploring Each Layer

Once the server is running at `http://127.0.0.1:8000`, follow these steps to see every architectural layer in action:

1. **Baseline (`START LOCAL`)**:
   Run the minimal SDK script before production wrappers:
   ```bash
   uv run python scripts/start_local.py
   ```
   Or open [`notebooks/01_start_local.ipynb`](notebooks/01_start_local.ipynb).

2. **Agentic RAG & Tool Calling (`Client Chat` tab)**:
   - Click the preset **"Math tool + LiteLLM routing"** or ask:
     `Calculate 2500 * 1200 tokens and explain how LiteLLM governs routing.`
   - Watch the left **Execution Path** rail highlight each layer (`SERVICE EDGE` → `CONTRACTS` → `FAST STATE` → `AGENT CORE` → `DURABLE DATA` → `MODEL ACCESS` → `OBSERVABILITY`) with live millisecond latencies, tool call outputs, and `[1]`, `[2]` citations from `Postgres + pgvector`.

3. **Redis TTL Cache Hit (`FAST STATE`)**:
   - Send the exact same query a second time with **Redis Cache** checked.
   - Notice `REDIS CACHE HIT` (`0` tokens, `$0.00` cost, single-digit/low millisecond latency).

4. **Human-in-the-Loop Postgres Checkpoint (`AGENT CORE`)**:
   - Check **Require Review Checkpoint** (or click **"Trigger checkpoint review"**) and send the message.
   - The `LangGraph` workflow pauses at `interrupt()` and persists its checkpoint in Postgres (`status: awaiting_review`).
   - Edit the draft or add a reviewer note in the review banner and click **Approve & Resume** (`POST /chat/resume`) to resume from the exact Postgres checkpoint.

5. **Document Ingestion & Cache Invalidation (`Knowledge Base` tab)**:
   - Paste any Markdown or text document under **Ingest Document into Postgres + pgvector** and submit (`POST /documents/ingest`).
   - Chunks are embedded into 384-d vectors with an HNSW index, `corpus_version` increments (automatically invalidating stale Redis cached answers), and **Semantic Similarity Search** (`<=>` cosine) immediately retrieves the new chunks.

6. **Out-of-Band Trace Waterfall (`Trace Inspector` tab)**:
   - Select any trace (or click the `trace:...` link on a chat response) to view nested spans, latency bars, token counts, and USD costs recorded asynchronously without blocking the request path.

7. **Quality & Evaluation Gate (`Eval Gate` tab or CLI)**:
   - Click **Run Eval Suite** in the UI (`POST /evals/run`) or run the full offline quality gate locally:
     ```bash
     uv run ruff check .
     uv run ruff format --check .
     uv run pytest -m "not integration"   # Offline CI gate (unit, API, evals)
     uv run pytest -v                     # Full suite including live Docker Postgres + Redis
     uv run python -m agent_system.evals.runner
     ```

---

## Optional Live Providers & External Observability

Leave keys blank in `.env` to run offline with the built-in grounded synthesizer, 384-d local semantic embedder, and Postgres trace store. Add any of these variables to `.env` to route live traffic externally:

- **Model Access (`LiteLLM`)**: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`
- **Observability**: `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` (and optional `LANGFUSE_HOST`), `OPIK_API_KEY` (and optional `OPIK_WORKSPACE`)
