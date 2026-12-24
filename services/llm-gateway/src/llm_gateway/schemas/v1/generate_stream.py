from pydantic import BaseModel

from llm_gateway.schemas.v1.generate import Usage


class DeltaEvent(BaseModel):
    text: str


class DoneEvent(BaseModel):
    usage: Usage


class ErrorEvent(BaseModel):
    detail: str
