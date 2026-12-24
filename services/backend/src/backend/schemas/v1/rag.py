from uuid import UUID

from pydantic import BaseModel, Field

from backend.core.constants import MAX_QUERY_CHARS


class RagAnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    collection_ids: list[UUID] = Field(min_length=1)


class Citation(BaseModel):
    number: int = Field(description="The [n] mark in the answer that points to this source")
    chunk_id: UUID
    document_id: UUID
    title: str
    page: int | None
    text: str


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class RagAnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    reranked: bool = Field(description="False means the sources may be less accurate")
    usage: Usage


class DeltaEvent(BaseModel):
    text: str


class DoneEvent(BaseModel):
    citations: list[Citation]
    reranked: bool = Field(description="False means the sources may be less accurate")
    usage: Usage


class ErrorEvent(BaseModel):
    detail: str
