from uuid import UUID

from pydantic import BaseModel


class ChunkPayload(BaseModel):
    """Payload точки в Qdrant: по этой модели пишем и по ней же читаем."""

    collection_id: UUID
    document_id: UUID
    version_id: UUID
    is_active: bool
    title: str
    language: str
    page: int | None
    chunk_index: int
    text: str
