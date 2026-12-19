from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient

from search.api import health
from search.clients.llm_gateway.client import LLMGatewayClient
from search.core.config import Settings
from search.storage.chunk_store import ChunkStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    qdrant = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        chunk_store = ChunkStore(qdrant, settings.qdrant_collection, settings.embedding_dim)
        await chunk_store.ensure_collection()
        async with httpx2.AsyncClient(
            base_url=settings.llm_gateway_url, timeout=settings.llm_gateway_timeout_s
        ) as http:
            app.state.chunk_store = chunk_store
            app.state.llm_gateway = LLMGatewayClient(http)
            yield
    finally:
        await qdrant.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="search", lifespan=lifespan)
    app.state.settings = settings or Settings()
    app.include_router(health.router)
    return app
