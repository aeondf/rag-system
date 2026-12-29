import asyncio
import hashlib
from dataclasses import dataclass
from typing import Annotated, BinaryIO

from fastapi import Depends, HTTPException, UploadFile, status

from knowledge.core.constants import ALLOWED_MIME_TYPES, MAX_FILE_BYTES


@dataclass(frozen=True)
class Upload:
    content: BinaryIO
    sha256: str
    mime_type: str
    size_bytes: int


async def checked_upload(file: UploadFile) -> Upload:
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Supported file types: {', '.join(sorted(ALLOWED_MIME_TYPES))}",
        )
    if not file.size:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "File is empty")
    if file.size > MAX_FILE_BYTES:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"File is larger than {MAX_FILE_BYTES} bytes"
        )

    # Поток нужен, чтобы хеш большого файла не задерживал остальные запросы.
    sha256 = await asyncio.to_thread(_sha256, file.file)
    await file.seek(0)
    return Upload(file.file, sha256, file.content_type, file.size)


def _sha256(content: BinaryIO) -> str:
    digest = hashlib.sha256()
    while part := content.read(1024 * 1024):
        digest.update(part)
    return digest.hexdigest()


UploadDep = Annotated[Upload, Depends(checked_upload)]
