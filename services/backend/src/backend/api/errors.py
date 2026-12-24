import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from backend.clients.llm_gateway.errors import LLMGatewayError
from backend.clients.search.errors import SearchError

logger = logging.getLogger(__name__)


# Подробности только в лог: backend публичный, клиенту незачем знать, что внутри.
async def search_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("%s", exc)
    return _bad_gateway("Search is unavailable")


async def llm_gateway_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("%s", exc)
    return _bad_gateway("Answer generation is unavailable")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(SearchError, search_error_handler)
    app.add_exception_handler(LLMGatewayError, llm_gateway_error_handler)


def _bad_gateway(detail: str) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": detail})
