import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from backend.clients.search.errors import SearchError

logger = logging.getLogger(__name__)


async def search_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # Подробности только в лог: backend публичный, клиенту незачем знать, что внутри.
    logger.error("%s", exc)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": "Search is unavailable"}
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(SearchError, search_error_handler)
