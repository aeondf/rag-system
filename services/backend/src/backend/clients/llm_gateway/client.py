import httpx2
import pydantic

from backend.clients.llm_gateway.errors import LLMGatewayError
from backend.clients.llm_gateway.schemas import GenerateResponse


class LLMGatewayClient:
    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def generate(self, model: str, system: str, prompt: str) -> GenerateResponse:
        body = {"model": model, "system": system, "prompt": prompt}
        try:
            response = await self._http.post("/v1/generate", json=body)
            response.raise_for_status()
            return GenerateResponse.model_validate_json(response.content)
        except httpx2.HTTPStatusError as exc:
            status = exc.response.status_code
            raise LLMGatewayError(f"llm-gateway returned {status}: {exc.response.text}") from exc
        except (httpx2.HTTPError, pydantic.ValidationError) as exc:
            raise LLMGatewayError(f"llm-gateway request failed: {type(exc).__name__}") from exc
