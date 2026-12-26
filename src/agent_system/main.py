"""Uvicorn + FastAPI application entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent_system.api.deps import AppContainer, build_container
from agent_system.api.routes import router
from agent_system.config import get_settings

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(container_override: AppContainer | None = None) -> FastAPI:
    """Create configured FastAPI application with lifespan management."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container_override is not None:
            app.state.container = container_override
            yield
            return

        container = await build_container(get_settings())
        app.state.container = container
        try:
            yield
        finally:
            await container.shutdown()

    app = FastAPI(
        title="Production AI Agent System",
        version="0.1.0",
        description=(
            "Reference implementation of a production Python AI agent stack: "
            "Uvicorn + FastAPI, Pydantic, LangGraph, Postgres + pgvector, Redis, "
            "LiteLLM, Langfuse/Opik, Pytest, uv, and Ruff."
        ),
        lifespan=lifespan,
    )
    if container_override is not None:
        app.state.container = container_override

    app.include_router(router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_client() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()


def run() -> None:
    """CLI entrypoint for launching Uvicorn."""
    settings = get_settings()
    uvicorn.run(
        "agent_system.main:app",
        host=settings.app_host,
        port=settings.app_port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    run()
