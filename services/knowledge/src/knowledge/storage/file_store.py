from contextlib import suppress
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from types_aiobotocore_s3 import S3Client


class FileStore:
    def __init__(self, client: "S3Client", bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    async def ensure_bucket(self) -> None:
        with suppress(self._client.exceptions.BucketAlreadyOwnedByYou):
            await self._client.create_bucket(Bucket=self._bucket)

    async def put(self, key: str, content: BinaryIO, mime_type: str) -> None:
        await self._client.put_object(
            Bucket=self._bucket, Key=key, Body=content, ContentType=mime_type
        )
