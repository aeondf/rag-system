from uuid import UUID

from pydantic import BaseModel


class FoundChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID
    title: str
    page: int | None
    score: float
    text: str


class SearchResponse(BaseModel):
    reranked: bool
    results: list[FoundChunk]
