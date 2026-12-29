from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True)
class Collection:
    id: UUID
    name: str
    created_at: datetime


@dataclass(frozen=True)
class Document:
    id: UUID
    collection_id: UUID
    title: str
    source_uri: str | None
    active_version_id: UUID | None
    created_at: datetime


@dataclass(frozen=True)
class DocumentVersion:
    id: UUID
    document_id: UUID
    sha256: str
    storage_key: str
    mime_type: str
    size_bytes: int
    created_at: datetime
