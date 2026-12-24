from uuid import UUID

from pydantic import BaseModel, Field

from backend.core.constants import MAX_QUERY_CHARS, MAX_TOP_K


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    collection_ids: list[UUID] = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=MAX_TOP_K)


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID
    title: str
    page: int | None
    score: float
    text: str


class RetrieveResponse(BaseModel):
    reranked: bool = Field(description="False means the order is less accurate")
    results: list[RetrievedChunk]
