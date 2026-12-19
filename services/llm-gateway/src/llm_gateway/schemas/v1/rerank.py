from typing import Annotated

from pydantic import BaseModel, Field

from llm_gateway.schemas.v1.common import ModelName


class RerankRequest(BaseModel):
    model: ModelName
    query: str = Field(min_length=1)
    documents: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)
    top_n: int | None = Field(default=None, ge=1, description="Omitted: all documents.")


class RerankItem(BaseModel):
    index: int = Field(description="Position of the document in the request's documents.")
    relevance_score: float


class RerankResponse(BaseModel):
    model: str
    results: list[RerankItem] = Field(description="Sorted by relevance_score, best first.")
