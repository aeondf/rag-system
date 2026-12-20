from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient

from search.api import health, v1
from search.api.errors import register_error_handlers
from search.clients.llm_gateway.client import LLMGatewayClient
from search.core.config import Settings
from search.storage.chunk_store import ChunkStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    qdrant = AsyncQdrantClient(location=settings.qdrant_url)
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
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    return app
