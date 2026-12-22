import httpx2
import pydantic

from search.clients.llm_gateway.errors import LLMGatewayError
from search.clients.llm_gateway.schemas import EmbeddingsResponse, RerankItem, RerankResponse


class LLMGatewayClient:
    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        body = {"model": model, "texts": texts}
        response = await self._post("/v1/embeddings", body, EmbeddingsResponse)
        return response.embeddings

    async def rerank(
        self, model: str, query: str, documents: list[str], top_n: int
    ) -> list[RerankItem]:
        body = {"model": model, "query": query, "documents": documents, "top_n": top_n}
        response = await self._post("/v1/rerank", body, RerankResponse)
        return response.results

    async def _post[T: pydantic.BaseModel](self, path: str, body: object, schema: type[T]) -> T:
        try:
            response = await self._http.post(path, json=body)
            response.raise_for_status()
            return schema.model_validate_json(response.content)
        except httpx2.HTTPStatusError as exc:
            status = exc.response.status_code
            raise LLMGatewayError(f"llm-gateway returned {status}: {exc.response.text}") from exc
        except (httpx2.HTTPError, pydantic.ValidationError) as exc:
            raise LLMGatewayError(f"llm-gateway request failed: {type(exc).__name__}") from exc
