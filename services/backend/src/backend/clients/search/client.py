from uuid import UUID

import httpx2

from backend.clients.search.errors import search_errors
from backend.clients.search.schemas import SearchResponse


class SearchClient:
    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def search(self, query: str, collection_ids: list[UUID], top_k: int) -> SearchResponse:
        body = {
            "query": query,
            "collection_ids": [str(collection_id) for collection_id in collection_ids],
            "top_k": top_k,
        }
        with search_errors():
            response = await self._http.post("/v1/search", json=body)
            response.raise_for_status()
            return SearchResponse.model_validate_json(response.content)
