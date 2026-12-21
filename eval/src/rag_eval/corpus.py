from pathlib import Path
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, TypeAdapter


class CorpusDocument(BaseModel):
    slug: str
    title: str
    language: Literal["ru", "en"]
    path: Path
    source_url: str

    @property
    def document_id(self) -> UUID:
        unique_key = f"{self.language}:{self.slug}"
        return uuid5(NAMESPACE_URL, unique_key)


_MANIFEST = TypeAdapter(list[CorpusDocument])


def load_corpus(manifest: Path) -> list[CorpusDocument]:
    return _MANIFEST.validate_json(manifest.read_bytes())
