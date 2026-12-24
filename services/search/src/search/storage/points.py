from uuid import UUID, uuid5

from qdrant_client import models

from search.storage.payload import ChunkPayload
from search.storage.records import FoundChunk


def chunk_id(version_id: UUID, index: int) -> UUID:
    # Детерминированный id: повторная запись версии перезаписывает те же точки.
    return uuid5(version_id, str(index))


def found_chunks(points: list[models.ScoredPoint]) -> list[FoundChunk]:
    return [
        FoundChunk(
            chunk_id=UUID(str(point.id)),
            score=point.score,
            payload=ChunkPayload.model_validate(point.payload),
        )
        for point in points
    ]
