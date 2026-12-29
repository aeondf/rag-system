from uuid import UUID

from fastapi import APIRouter, status

from knowledge.api.deps import DocumentStoreDep, FileStoreDep, VersionStoreDep
from knowledge.api.uploads import UploadDep
from knowledge.schemas.v1.versions import VersionResponse

router = APIRouter(tags=["versions"])


@router.post("/documents/{document_id}/versions", status_code=status.HTTP_201_CREATED)
async def upload_version(
    document_id: UUID,
    upload: UploadDep,
    documents: DocumentStoreDep,
    files: FileStoreDep,
    versions: VersionStoreDep,
) -> VersionResponse:
    await documents.get(document_id)
    storage_key = f"{document_id}/{upload.sha256}"

    # Сначала файл, потом строка: иначе сбой RustFS оставит версию без файла.
    await files.put(storage_key, upload.content, upload.mime_type)
    version = await versions.create(
        document_id, upload.sha256, storage_key, upload.mime_type, upload.size_bytes
    )
    return VersionResponse.model_validate(version)
