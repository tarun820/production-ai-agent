"""FastAPI HTTP entry package."""

from agent_system.api.deps import AppContainer, build_container, get_container
from agent_system.api.routes import router

__all__ = ["AppContainer", "build_container", "get_container", "router"]
