from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class Collection(BaseModel):
    id: UUID
    name: str
    created_at: datetime


class Document(BaseModel):
    id: UUID
    collection_id: UUID
    title: str
    source_uri: str | None
    active_version_id: UUID | None
    created_at: datetime


class DocumentVersion(BaseModel):
    id: UUID
    document_id: UUID
    sha256: str
    mime_type: str
    size_bytes: int
    created_at: datetime
