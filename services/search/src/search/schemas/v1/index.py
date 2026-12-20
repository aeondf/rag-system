from uuid import UUID

from pydantic import BaseModel, Field

from search.core.constants import MAX_CHUNK_CHARS, MAX_CHUNKS_PER_REQUEST


class IndexChunk(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHUNK_CHARS)
    page: int | None = Field(default=None, ge=1, description="Page in the source file, if any")


class IndexVersionRequest(BaseModel):
    collection_id: UUID
    title: str = Field(min_length=1)
    language: str = Field(pattern=r"^[a-z]{2}$", examples=["ru", "en"], description="ISO 639-1")
    is_active: bool
    chunks: list[IndexChunk] = Field(min_length=1, max_length=MAX_CHUNKS_PER_REQUEST)


class IndexVersionResponse(BaseModel):
    indexed_chunks: int
