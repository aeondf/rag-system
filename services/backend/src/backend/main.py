from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI

from backend.api import health, v1
from backend.api.errors import register_error_handlers
from backend.clients.search.client import SearchClient
from backend.core.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with httpx2.AsyncClient(
        base_url=settings.search_url, timeout=settings.search_timeout_s
    ) as http:
        app.state.search = SearchClient(http)
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="backend", lifespan=lifespan)
    app.state.settings = settings or Settings()
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    return app
