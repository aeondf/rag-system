import httpx2
import pydantic

from search.clients.llm_gateway.errors import LLMGatewayError
from search.clients.llm_gateway.schemas import EmbeddingsResponse


class LLMGatewayClient:
    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        try:
            response = await self._http.post(
                "/v1/embeddings", json={"model": model, "texts": texts}
            )
            response.raise_for_status()
            return EmbeddingsResponse.model_validate_json(response.content).embeddings
        except httpx2.HTTPStatusError as exc:
            status = exc.response.status_code
            raise LLMGatewayError(f"llm-gateway returned {status}: {exc.response.text}") from exc
        except (httpx2.HTTPError, pydantic.ValidationError) as exc:
            raise LLMGatewayError(f"llm-gateway request failed: {type(exc).__name__}") from exc
