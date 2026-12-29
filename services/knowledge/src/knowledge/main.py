from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from knowledge.api import health, v1
from knowledge.api.errors import register_error_handlers
from knowledge.core.config import Settings
from knowledge.storage.collection_store import CollectionStore
from knowledge.storage.document_store import DocumentStore
from knowledge.storage.file_store import FileStore
from knowledge.storage.s3 import open_s3_client
from knowledge.storage.version_store import VersionStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with (
        asyncpg.create_pool(
            settings.database_url.get_secret_value(),
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            command_timeout=settings.db_command_timeout_s,
        ) as pool,
        open_s3_client(settings) as s3,
    ):
        file_store = FileStore(s3, settings.s3_bucket)
        await file_store.ensure_bucket()
        app.state.file_store = file_store
        app.state.collection_store = CollectionStore(pool)
        app.state.document_store = DocumentStore(pool)
        app.state.version_store = VersionStore(pool)
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="knowledge", lifespan=lifespan)
    app.state.settings = settings or Settings()
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    return app
