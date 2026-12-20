from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from search.clients.llm_gateway.errors import LLMGatewayError


async def llm_gateway_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": str(exc)})


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(LLMGatewayError, llm_gateway_error_handler)
