from typing import Annotated

from pydantic import BaseModel, Field

from llm_gateway.schemas.v1.common import ModelName


class EmbeddingsRequest(BaseModel):
    model: ModelName
    texts: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)


class EmbeddingsUsage(BaseModel):
    input_tokens: int


class EmbeddingsResponse(BaseModel):
    model: str
    embeddings: list[list[float]]
    usage: EmbeddingsUsage
