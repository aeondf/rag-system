from uuid import UUID

from fastapi import APIRouter, Response, status

from knowledge.api.deps import DocumentStoreDep, FileStoreDep, VersionStoreDep
from knowledge.api.uploads import UploadDep
from knowledge.schemas.v1.versions import VersionResponse

router = APIRouter(tags=["versions"])


@router.post(
    "/documents/{document_id}/versions",
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": VersionResponse, "description": "The file was uploaded before"}},
)
async def upload_version(
    document_id: UUID,
    upload: UploadDep,
    response: Response,
    documents: DocumentStoreDep,
    files: FileStoreDep,
    versions: VersionStoreDep,
) -> VersionResponse:
    await documents.get(document_id)
    storage_key = f"{document_id}/{upload.sha256}"

    # Сначала файл, потом строка: иначе сбой RustFS оставит версию без файла.
    await files.put(storage_key, upload.content, upload.mime_type)
    version, created = await versions.get_or_create(
        document_id, upload.sha256, storage_key, upload.mime_type, upload.size_bytes
    )
    if not created:
        response.status_code = status.HTTP_200_OK
    return VersionResponse.model_validate(version)


@router.get("/documents/{document_id}/versions")
async def list_versions(
    document_id: UUID, documents: DocumentStoreDep, versions: VersionStoreDep
) -> list[VersionResponse]:
    await documents.get(document_id)
    found = await versions.list_of(document_id)
    return [VersionResponse.model_validate(version) for version in found]
