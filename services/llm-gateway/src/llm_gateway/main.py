from fastapi import FastAPI

from llm_gateway.api import health, v1
from llm_gateway.core.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="llm-gateway")
    app.state.settings = settings or Settings()
    app.include_router(health.router)
    app.include_router(v1.router)
    return app
