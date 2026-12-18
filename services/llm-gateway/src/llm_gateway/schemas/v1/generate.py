from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    model: str = Field(pattern=r"^[a-z0-9-]+/.+$", examples=["deepseek/deepseek-chat"])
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
