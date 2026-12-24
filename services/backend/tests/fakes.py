from uuid import UUID

from backend.clients.search.errors import SearchError
from backend.clients.search.schemas import FoundChunk


class FakeSearch:
    def __init__(self) -> None:
        self.chunks: list[FoundChunk] = []
        self.calls: list[tuple[str, list[UUID], int]] = []
        self.error: SearchError | None = None

    async def search(self, query: str, collection_ids: list[UUID], top_k: int) -> list[FoundChunk]:
        self.calls.append((query, collection_ids, top_k))
        if self.error is not None:
            raise self.error
        return self.chunks
