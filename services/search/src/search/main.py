from fastapi import FastAPI

from search.api import health


def create_app() -> FastAPI:
    app = FastAPI(title="search")
    app.include_router(health.router)
    return app
