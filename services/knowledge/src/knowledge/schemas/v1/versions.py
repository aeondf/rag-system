from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class VersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    sha256: str
    mime_type: str
    size_bytes: int
    created_at: datetime
