from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CreateDocumentRequest(BaseModel):
    title: str
    source_uri: str | None = Field(
        default=None,
        examples=["https://arxiv.org/abs/2212.10496"],
        description="Where the document came from",
    )


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    collection_id: UUID
    title: str
    source_uri: str | None
    active_version_id: UUID | None = Field(description="Null until a version is ready for search")
    created_at: datetime
