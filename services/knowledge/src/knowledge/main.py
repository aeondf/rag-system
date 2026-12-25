from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from knowledge.api import health
from knowledge.core.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with asyncpg.create_pool(
        settings.database_url.get_secret_value(),
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        command_timeout=settings.db_command_timeout_s,
    ) as pool:
        app.state.pool = pool
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="knowledge", lifespan=lifespan)
    app.state.settings = settings or Settings()
    app.include_router(health.router)
    return app
