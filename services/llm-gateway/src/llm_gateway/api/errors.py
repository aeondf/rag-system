from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from llm_gateway.core.providers.errors import ProviderError


async def provider_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": f"Provider error: {exc}"},
    )


async def timeout_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content={"detail": "Provider did not answer in time"},
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ProviderError, provider_error_handler)
    app.add_exception_handler(TimeoutError, timeout_error_handler)
