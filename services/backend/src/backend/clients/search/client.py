from uuid import UUID

import httpx2
import pydantic

from backend.clients.search.errors import SearchError
from backend.clients.search.schemas import FoundChunk, SearchResponse


class SearchClient:
    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def search(self, query: str, collection_ids: list[UUID], top_k: int) -> list[FoundChunk]:
        body = {
            "query": query,
            "collection_ids": [str(collection_id) for collection_id in collection_ids],
            "top_k": top_k,
        }
        try:
            response = await self._http.post("/v1/search", json=body)
            response.raise_for_status()
            return SearchResponse.model_validate_json(response.content).results
        except httpx2.HTTPStatusError as exc:
            status = exc.response.status_code
            raise SearchError(f"search returned {status}: {exc.response.text}") from exc
        except (httpx2.HTTPError, pydantic.ValidationError) as exc:
            raise SearchError(f"search request failed: {type(exc).__name__}") from exc
