from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx2
import pydantic

# Ошибки в самом запросе: нет такого документа, имя занято, файл не подходит.
_REJECTED = {404, 409, 413, 415, 422}


class KnowledgeError(Exception):
    pass


class KnowledgeRejectedError(Exception):
    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(f"knowledge rejected the request with {status_code}")
        self.status_code = status_code
        self.detail = detail


@contextmanager
def knowledge_errors() -> Iterator[None]:
    try:
        yield
    except httpx2.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in _REJECTED:
            raise KnowledgeRejectedError(status, exc.response.json()["detail"]) from exc
        raise KnowledgeError(f"knowledge returned {status}: {exc.response.text}") from exc
    except (httpx2.HTTPError, pydantic.ValidationError) as exc:
        raise KnowledgeError(f"knowledge request failed: {type(exc).__name__}") from exc
