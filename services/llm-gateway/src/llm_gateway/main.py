from fastapi import FastAPI

from llm_gateway.api import health, v1


def create_app() -> FastAPI:
    app = FastAPI(title="llm-gateway")
    app.include_router(health.router)
    app.include_router(v1.router)
    return app


app = create_app()
