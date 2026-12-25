from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from knowledge.api import health, v1
from knowledge.api.errors import register_error_handlers
from knowledge.core.config import Settings
from knowledge.storage.collection_store import CollectionStore
from knowledge.storage.document_store import DocumentStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with asyncpg.create_pool(
        settings.database_url.get_secret_value(),
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        command_timeout=settings.db_command_timeout_s,
    ) as pool:
        app.state.collection_store = CollectionStore(pool)
        app.state.document_store = DocumentStore(pool)
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="knowledge", lifespan=lifespan)
    app.state.settings = settings or Settings()
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    return app
