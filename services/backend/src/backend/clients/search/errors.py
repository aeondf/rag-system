from collections.abc import Iterator
from contextlib import contextmanager

import httpx2
import pydantic


class SearchError(Exception):
    pass


@contextmanager
def search_errors() -> Iterator[None]:
    try:
        yield
    except httpx2.HTTPStatusError as exc:
        status = exc.response.status_code
        raise SearchError(f"search returned {status}: {exc.response.text}") from exc
    except (httpx2.HTTPError, pydantic.ValidationError) as exc:
        raise SearchError(f"search request failed: {type(exc).__name__}") from exc
