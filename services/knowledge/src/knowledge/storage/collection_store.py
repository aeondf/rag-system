from uuid import UUID

import asyncpg

from knowledge.storage.errors import ConflictError
from knowledge.storage.records import Collection


class CollectionStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(self, name: str) -> Collection:
        try:
            [row] = await self._pool.fetch(
                "INSERT INTO collections (name) VALUES ($1) RETURNING id, name, created_at",
                name,
            )
        except asyncpg.UniqueViolationError as exc:
            raise ConflictError("Collection with this name already exists") from exc
        return Collection(**row)

    async def list_all(self) -> list[Collection]:
        rows = await self._pool.fetch("SELECT id, name, created_at FROM collections ORDER BY id")
        return [Collection(**row) for row in rows]

    async def delete(self, collection_id: UUID) -> None:
        try:
            await self._pool.execute("DELETE FROM collections WHERE id = $1", collection_id)
        except asyncpg.ForeignKeyViolationError as exc:
            raise ConflictError("Collection still has documents") from exc
