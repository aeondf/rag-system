from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from search.core.constants import MAX_QUERY_CHARS


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    collection_ids: list[UUID] = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)
    mode: Literal["dense", "bm25", "hybrid"] = "dense"
    rerank: bool = False


class SearchHit(BaseModel):
    chunk_id: UUID
    score: float = Field(
        description="Higher is better. Not comparable between modes or with rerank"
    )
    text: str
    collection_id: UUID
    document_id: UUID
    version_id: UUID
    title: str
    page: int | None
    chunk_index: int


class SearchResponse(BaseModel):
    results: list[SearchHit]
