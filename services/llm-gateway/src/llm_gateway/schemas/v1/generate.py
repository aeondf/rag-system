from pydantic import BaseModel, Field

from llm_gateway.schemas.v1.common import ModelName


class GenerateRequest(BaseModel):
    model: ModelName
    system: str | None = Field(
        default=None,
        description="Omitted: the service default_system_prompt is used. Empty string: none.",
    )
    prompt: str = Field(min_length=1)


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class GenerateResponse(BaseModel):
    model: str
    text: str
    usage: Usage
