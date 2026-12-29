from uuid import UUID

from fastapi import APIRouter, Response, UploadFile, status

from backend.api.deps import KnowledgeDep
from backend.schemas.v1.versions import VersionResponse

router = APIRouter(tags=["versions"])


@router.post(
    "/documents/{document_id}/versions",
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": VersionResponse, "description": "The file was uploaded before"}},
)
async def upload_version(
    document_id: UUID, file: UploadFile, response: Response, knowledge: KnowledgeDep
) -> VersionResponse:
    mime_type = file.content_type or "application/octet-stream"
    version, created = await knowledge.upload_version(document_id, file.file, mime_type)
    if not created:
        response.status_code = status.HTTP_200_OK
    return VersionResponse.model_validate(version)


@router.get("/documents/{document_id}/versions")
async def list_versions(document_id: UUID, knowledge: KnowledgeDep) -> list[VersionResponse]:
    versions = await knowledge.list_versions(document_id)
    return [VersionResponse.model_validate(version) for version in versions]
