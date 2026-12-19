from qdrant_client import AsyncQdrantClient, models

from search.core.constants import DENSE_VECTOR


class ChunkStore:
    def __init__(self, client: AsyncQdrantClient, collection: str, dim: int) -> None:
        self._client = client
        self._collection = collection
        self._dim = dim

    async def ensure_collection(self) -> None:
        if not await self._client.collection_exists(self._collection):
            await self._client.create_collection(
                self._collection,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(
                        size=self._dim, distance=models.Distance.COSINE
                    )
                },
            )
            return

        info = await self._client.get_collection(self._collection)
        vectors = info.config.params.vectors
        existing = vectors.get(DENSE_VECTOR) if isinstance(vectors, dict) else None
        if existing is None or existing.size != self._dim:
            raise RuntimeError(
                f"Collection {self._collection!r} does not have a {self._dim}-dim "
                f"{DENSE_VECTOR!r} vector: embedding model changed, the collection must be rebuilt"
            )
