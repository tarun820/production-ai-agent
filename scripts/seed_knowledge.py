"""Seed default technical knowledge documents into Postgres + pgvector."""

import asyncio

from agent_system.api.deps import seed_default_corpus_if_empty
from agent_system.config import get_settings
from agent_system.data.embeddings import create_embedder
from agent_system.data.postgres import PostgresStore


async def main() -> None:
    settings = get_settings()
    store = PostgresStore(dsn=settings.database_url, embedding_dim=settings.embedding_dim)
    await store.initialize()
    try:
        embedder = create_embedder(settings)
        seeded = await seed_default_corpus_if_empty(store, embedder)
        docs, chunks, _ = await store.get_counts()
        print(f"Seeded {seeded} new documents. Total indexed: {docs} docs, {chunks} chunks.")
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
