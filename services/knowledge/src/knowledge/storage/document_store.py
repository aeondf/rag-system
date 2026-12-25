from uuid import UUID

import asyncpg

from knowledge.storage.errors import NotFoundError
from knowledge.storage.records import Document


class DocumentStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(self, collection_id: UUID, title: str, source_uri: str | None) -> Document:
        try:
            [row] = await self._pool.fetch(
                """
                INSERT INTO documents (collection_id, title, source_uri)
                VALUES ($1, $2, $3)
                RETURNING id, collection_id, title, source_uri, active_version_id, created_at
                """,
                collection_id,
                title,
                source_uri,
            )
        except asyncpg.ForeignKeyViolationError as exc:
            raise NotFoundError("Collection not found") from exc
        return Document(**row)

    async def list_in(self, collection_id: UUID) -> list[Document]:
        rows = await self._pool.fetch(
            """
            SELECT id, collection_id, title, source_uri, active_version_id, created_at
            FROM documents
            WHERE collection_id = $1 AND deleted_at IS NULL
            ORDER BY id
            """,
            collection_id,
        )
        if not rows and not await self._collection_exists(collection_id):
            raise NotFoundError("Collection not found")
        return [Document(**row) for row in rows]

    async def get(self, document_id: UUID) -> Document:
        row = await self._pool.fetchrow(
            """
            SELECT id, collection_id, title, source_uri, active_version_id, created_at
            FROM documents
            WHERE id = $1 AND deleted_at IS NULL
            """,
            document_id,
        )
        if row is None:
            raise NotFoundError("Document not found")
        return Document(**row)

    async def delete(self, document_id: UUID) -> None:
        await self._pool.execute(
            "UPDATE documents SET deleted_at = now() WHERE id = $1 AND deleted_at IS NULL",
            document_id,
        )

    async def _collection_exists(self, collection_id: UUID) -> bool:
        exists: bool = await self._pool.fetchval(
            "SELECT EXISTS (SELECT 1 FROM collections WHERE id = $1)", collection_id
        )
        return exists
