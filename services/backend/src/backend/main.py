from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI

from backend.api import health, v1
from backend.api.errors import register_error_handlers
from backend.clients.knowledge.client import KnowledgeClient
from backend.clients.llm_gateway.client import LLMGatewayClient
from backend.clients.search.client import SearchClient
from backend.core.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with (
        httpx2.AsyncClient(
            base_url=settings.search_url, timeout=settings.search_timeout_s
        ) as search_http,
        httpx2.AsyncClient(
            base_url=settings.llm_gateway_url, timeout=settings.llm_gateway_timeout_s
        ) as llm_gateway_http,
        httpx2.AsyncClient(
            base_url=settings.knowledge_url, timeout=settings.knowledge_timeout_s
        ) as knowledge_http,
    ):
        app.state.search = SearchClient(search_http)
        app.state.llm_gateway = LLMGatewayClient(llm_gateway_http)
        app.state.knowledge = KnowledgeClient(knowledge_http)
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="backend", lifespan=lifespan)
    app.state.settings = settings or Settings()
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    return app
