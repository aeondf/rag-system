from typing import Any

from pydantic import BaseModel, Field

from llm_gateway.schemas.v1.common import ModelName


class GenerateRequest(BaseModel):
    model: ModelName
    system: str | None = Field(
        default=None,
        description="Omitted: the service default_system_prompt is used. Empty string: none.",
    )
    prompt: str = Field(min_length=1)
    json_schema: dict[str, Any] | None = Field(
        default=None,
        description="The answer will be JSON of this schema. DeepSeek does not support it.",
    )


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class GenerateResponse(BaseModel):
    model: str
    text: str
    usage: Usage
