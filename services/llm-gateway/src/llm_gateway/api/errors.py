from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from llm_gateway.core.providers.base import ProviderError


async def provider_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": f"Provider error: {exc}"},
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ProviderError, provider_error_handler)
