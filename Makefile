.PHONY: up down dev test eval lint fmt lock seed local

up:
	docker compose up -d postgres redis

down:
	docker compose down

lock:
	uv lock

sync:
	uv sync --all-groups

seed:
	uv run python scripts/seed_knowledge.py

dev:
	uv run uvicorn agent_system.main:app --host 0.0.0.0 --port 8000 --reload

test:
	uv run pytest -m "not integration"

test-all:
	uv run pytest

eval:
	uv run python -m agent_system.evals.runner

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

local:
	uv run python scripts/start_local.py
