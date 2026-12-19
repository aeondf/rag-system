from fastapi import FastAPI

from llm_gateway.api import health, v1
from llm_gateway.api.errors import register_error_handlers
from llm_gateway.core.config import Settings
from llm_gateway.core.providers import build_providers


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    app = FastAPI(title="llm-gateway")
    app.state.settings = settings
    app.state.providers = build_providers(settings)
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    return app
