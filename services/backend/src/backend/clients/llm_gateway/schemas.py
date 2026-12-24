from pydantic import BaseModel


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class GenerateResponse(BaseModel):
    text: str
    usage: Usage


class TextDelta(BaseModel):
    text: str


class StreamEnd(BaseModel):
    usage: Usage


type StreamEvent = TextDelta | StreamEnd
