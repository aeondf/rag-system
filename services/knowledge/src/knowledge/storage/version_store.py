from uuid import UUID

import asyncpg

from knowledge.storage.errors import ConflictError
from knowledge.storage.records import DocumentVersion


class VersionStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self, document_id: UUID, sha256: str, storage_key: str, mime_type: str, size_bytes: int
    ) -> DocumentVersion:
        try:
            [row] = await self._pool.fetch(
                """
                INSERT INTO document_versions
                    (document_id, sha256, storage_key, mime_type, size_bytes)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id, document_id, sha256, storage_key, mime_type, size_bytes, created_at
                """,
                document_id,
                sha256,
                storage_key,
                mime_type,
                size_bytes,
            )
        except asyncpg.UniqueViolationError as exc:
            raise ConflictError("This file is already uploaded to the document") from exc
        return DocumentVersion(**row)
