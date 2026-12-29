from uuid import UUID

import asyncpg

from knowledge.storage.records import DocumentVersion


class VersionStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get_or_create(
        self, document_id: UUID, sha256: str, storage_key: str, mime_type: str, size_bytes: int
    ) -> tuple[DocumentVersion, bool]:
        row = await self._pool.fetchrow(
            """
            INSERT INTO document_versions
                (document_id, sha256, storage_key, mime_type, size_bytes)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (document_id, sha256) DO NOTHING
            RETURNING id, document_id, sha256, storage_key, mime_type, size_bytes, created_at
            """,
            document_id,
            sha256,
            storage_key,
            mime_type,
            size_bytes,
        )
        if row is not None:
            return DocumentVersion(**row), True

        [existing] = await self._pool.fetch(
            """
            SELECT id, document_id, sha256, storage_key, mime_type, size_bytes, created_at
            FROM document_versions
            WHERE document_id = $1 AND sha256 = $2
            """,
            document_id,
            sha256,
        )
        return DocumentVersion(**existing), False

    async def list_of(self, document_id: UUID) -> list[DocumentVersion]:
        rows = await self._pool.fetch(
            """
            SELECT id, document_id, sha256, storage_key, mime_type, size_bytes, created_at
            FROM document_versions
            WHERE document_id = $1
            ORDER BY id
            """,
            document_id,
        )
        return [DocumentVersion(**row) for row in rows]
