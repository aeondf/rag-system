from dataclasses import dataclass
from uuid import UUID

from search.storage.payload import ChunkPayload


@dataclass(frozen=True)
class VersionMeta:
    collection_id: UUID
    document_id: UUID
    version_id: UUID
    title: str
    language: str
    is_active: bool


@dataclass(frozen=True)
class EmbeddedChunk:
    text: str
    page: int | None
    vector: list[float]


@dataclass(frozen=True)
class FoundChunk:
    chunk_id: UUID
    score: float
    payload: ChunkPayload
