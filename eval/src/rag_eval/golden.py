import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

_HTML_TAG = re.compile(r"</?(table|tbody|thead|tr|td|th|sup|sub|small|span|br|b|u)\b[^>]*>")


class Evidence(BaseModel):
    slug: str
    # Одно и то же место статьи можно подтвердить любой из цитат.
    quotes: list[str] = Field(min_length=1)

    def is_in(self, text: str) -> bool:
        normalized = f" {normalize(text)} "
        return any(f" {normalize(quote)} " in normalized for quote in self.quotes)


class GoldenQuestion(BaseModel):
    id: str
    question: str
    language: Literal["ru", "en"]
    kind: Literal["fact", "table", "formula", "concept", "multi"]
    evidence: list[Evidence] = Field(min_length=1)


_GOLDEN = TypeAdapter(list[GoldenQuestion])


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", _HTML_TAG.sub(" ", text).lower()))


def load_golden(path: Path) -> list[GoldenQuestion]:
    return _GOLDEN.validate_json(path.read_bytes())
