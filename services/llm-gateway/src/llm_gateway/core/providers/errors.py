from collections.abc import Iterator
from contextlib import contextmanager

import openai
import pydantic


class ProviderError(Exception):
    pass


@contextmanager
def provider_errors() -> Iterator[None]:
    # Текст ошибки провайдера наружу не отдаём: OpenAI, например, повторяет в нём ключ.
    try:
        yield
    except openai.APIStatusError as exc:
        raise ProviderError(f"{type(exc).__name__} ({exc.status_code})") from exc
    except openai.APIError as exc:
        raise ProviderError(type(exc).__name__) from exc
    except pydantic.ValidationError as exc:
        raise ProviderError("Unexpected response format") from exc
