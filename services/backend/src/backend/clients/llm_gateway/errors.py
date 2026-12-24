from collections.abc import Iterator
from contextlib import contextmanager

import httpx2
import pydantic


class LLMGatewayError(Exception):
    pass


@contextmanager
def gateway_errors() -> Iterator[None]:
    try:
        yield
    except httpx2.HTTPStatusError as exc:
        status = exc.response.status_code
        raise LLMGatewayError(f"llm-gateway returned {status}: {exc.response.text}") from exc
    except (httpx2.HTTPError, pydantic.ValidationError) as exc:
        raise LLMGatewayError(f"llm-gateway request failed: {type(exc).__name__}") from exc
