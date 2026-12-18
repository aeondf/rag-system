from typing import Literal

from fastapi import APIRouter, FastAPI
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]


router = APIRouter()


@router.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


def create_app() -> FastAPI:
    app = FastAPI(title="llm-gateway")
    app.include_router(router)
    return app


app = create_app()
