from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Source(BaseModel):
    number: int
    title: str
    text: str


class Answer(BaseModel):
    answer: str
    citations: list[Source]
    reranked: bool


class _JudgeOutput(BaseModel):
    # OpenAI принимает схему, только если в ней запрещены лишние поля.
    model_config = ConfigDict(extra="forbid")


class Correctness(_JudgeOutput):
    explanation: str
    verdict: Literal["correct", "partial", "wrong", "refused"]


class Claim(_JudgeOutput):
    claim: str
    explanation: str
    supported: bool


class Faithfulness(_JudgeOutput):
    claims: list[Claim]

    @property
    def score(self) -> float | None:
        if not self.claims:
            return None
        return mean(claim.supported for claim in self.claims)


class Verdicts(BaseModel):
    correctness: Correctness
    faithfulness: Faithfulness
