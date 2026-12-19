from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI

from search.api import health
from search.clients.llm_gateway.client import LLMGatewayClient
from search.core.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with httpx2.AsyncClient(
        base_url=settings.llm_gateway_url, timeout=settings.llm_gateway_timeout_s
    ) as http:
        app.state.llm_gateway = LLMGatewayClient(http)
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="search", lifespan=lifespan)
    app.state.settings = settings or Settings()
    app.include_router(health.router)
    return app
