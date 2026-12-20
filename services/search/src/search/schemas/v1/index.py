from uuid import UUID

from pydantic import BaseModel, Field


class IndexChunk(BaseModel):
    text: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1, description="Page in the source file, if any")


class IndexVersionRequest(BaseModel):
    collection_id: UUID
    title: str = Field(min_length=1)
    language: str = Field(pattern=r"^[a-z]{2}$", examples=["ru", "en"], description="ISO 639-1")
    is_active: bool
    chunks: list[IndexChunk] = Field(min_length=1)


class IndexVersionResponse(BaseModel):
    indexed_chunks: int
