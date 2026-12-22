import re
from itertools import batched
from uuid import UUID, uuid5

from qdrant_client import AsyncQdrantClient, models

from search.core.constants import (
    BM25_VECTOR,
    DENSE_VECTOR,
    QDRANT_UPSERT_BATCH_SIZE,
    RRF_BM25_WEIGHT,
    RRF_CANDIDATES,
    RRF_DENSE_WEIGHT,
    RRF_K,
)
from search.storage.payload import ChunkPayload
from search.storage.records import EmbeddedChunk, FoundChunk, VersionMeta

# Приближённый поиск при фильтре по коллекции теряет часть выдачи, см. eval/README.md.
_EXACT = models.SearchParams(exact=True)


class ChunkStore:
    def __init__(self, client: AsyncQdrantClient, collection: str, dim: int) -> None:
        self._client = client
        self._collection = collection
        self._dim = dim

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self._collection):
            await self._check_vectors()
        else:
            await self._client.create_collection(
                self._collection,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(
                        size=self._dim, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    BM25_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        await self._ensure_payload_indexes()

    async def upsert_version(self, meta: VersionMeta, chunks: list[EmbeddedChunk]) -> None:
        points = [
            models.PointStruct(
                id=str(chunk_id(meta.version_id, index)),
                vector={
                    DENSE_VECTOR: chunk.vector,
                    BM25_VECTOR: bm25_document(chunk.text, meta.language),
                },
                payload=ChunkPayload(
                    collection_id=meta.collection_id,
                    document_id=meta.document_id,
                    version_id=meta.version_id,
                    is_active=meta.is_active,
                    title=meta.title,
                    language=meta.language,
                    page=chunk.page,
                    chunk_index=index,
                    text=chunk.text,
                ).model_dump(mode="json"),
            )
            for index, chunk in enumerate(chunks)
        ]
        for batch in batched(points, QDRANT_UPSERT_BATCH_SIZE, strict=False):
            await self._client.upsert(self._collection, points=list(batch), wait=True)

        # Сначала записываем, потом удаляем лишнее: версия всё время остаётся видна поиску.
        # Лишние точки остаются, если в прошлый раз в версии было больше чанков.
        await self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        _match("version_id", str(meta.version_id)),
                        models.FieldCondition(
                            key="chunk_index", range=models.Range(gte=len(chunks))
                        ),
                    ]
                )
            ),
            wait=True,
        )

    async def delete_version(self, document_id: UUID, version_id: UUID) -> None:
        # document_id в фильтре страхует от чужой версии: если пара не совпала, ничего не удалится.
        await self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        _match("document_id", str(document_id)),
                        _match("version_id", str(version_id)),
                    ]
                )
            ),
            wait=True,
        )

    async def search_dense(
        self, vector: list[float], collection_ids: list[UUID], limit: int
    ) -> list[FoundChunk]:
        return await self._search(vector, DENSE_VECTOR, collection_ids, limit)

    async def search_bm25(
        self, query: str, collection_ids: list[UUID], limit: int
    ) -> list[FoundChunk]:
        document = bm25_document(query, query_language(query))
        return await self._search(document, BM25_VECTOR, collection_ids, limit)

    async def search_hybrid(
        self, query: str, vector: list[float], collection_ids: list[UUID], limit: int
    ) -> list[FoundChunk]:
        visible = _visible_in(collection_ids)
        candidates = max(limit, RRF_CANDIDATES)
        response = await self._client.query_points(
            self._collection,
            prefetch=[
                models.Prefetch(
                    query=vector,
                    using=DENSE_VECTOR,
                    filter=visible,
                    params=_EXACT,
                    limit=candidates,
                ),
                models.Prefetch(
                    query=bm25_document(query, query_language(query)),
                    using=BM25_VECTOR,
                    filter=visible,
                    limit=candidates,
                ),
            ],
            query=models.RrfQuery(
                rrf=models.Rrf(k=RRF_K, weights=[RRF_DENSE_WEIGHT, RRF_BM25_WEIGHT])
            ),
            limit=limit,
            with_payload=True,
        )
        return _found_chunks(response.points)

    async def _search(
        self,
        query: list[float] | models.Document,
        using: str,
        collection_ids: list[UUID],
        limit: int,
    ) -> list[FoundChunk]:
        response = await self._client.query_points(
            self._collection,
            query=query,
            using=using,
            query_filter=_visible_in(collection_ids),
            search_params=_EXACT,
            limit=limit,
            with_payload=True,
        )
        return _found_chunks(response.points)

    async def _check_vectors(self) -> None:
        info = await self._client.get_collection(self._collection)
        params = info.config.params
        existing = params.vectors.get(DENSE_VECTOR) if isinstance(params.vectors, dict) else None
        if existing is None or existing.size != self._dim:
            raise RuntimeError(
                f"Collection {self._collection!r} does not have a {self._dim}-dim "
                f"{DENSE_VECTOR!r} vector: embedding model changed, the collection must be rebuilt"
            )
        if BM25_VECTOR not in (params.sparse_vectors or {}):
            raise RuntimeError(
                f"Collection {self._collection!r} does not have a {BM25_VECTOR!r} vector: "
                "the collection must be rebuilt"
            )

    async def _ensure_payload_indexes(self) -> None:
        # Индексы нужны полям из фильтров. Повторное создание индекса ничего не меняет.
        uuid_type = models.PayloadSchemaType.UUID
        await self._client.create_payload_index(self._collection, "collection_id", uuid_type)
        await self._client.create_payload_index(self._collection, "document_id", uuid_type)
        await self._client.create_payload_index(self._collection, "version_id", uuid_type)
        await self._client.create_payload_index(
            self._collection, "is_active", models.PayloadSchemaType.BOOL
        )


def chunk_id(version_id: UUID, index: int) -> UUID:
    # Детерминированный id: повторная запись версии перезаписывает те же точки.
    return uuid5(version_id, str(index))


def bm25_document(text: str, language: str) -> models.Document:
    # Вектор считает сам Qdrant. Если не передать language, стеммер будет английский.
    return models.Document(
        text=text, model="qdrant/bm25", options=models.Bm25Config(language=language)
    )


def query_language(query: str) -> str:
    # Русские вопросы полны английских терминов, поэтому хватает одной буквы кириллицы.
    return "ru" if re.search(r"[\u0400-\u04FF]", query) else "en"


def _visible_in(collection_ids: list[UUID]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="collection_id",
                match=models.MatchAny(any=[str(c) for c in collection_ids]),
            ),
            models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
        ]
    )


def _found_chunks(points: list[models.ScoredPoint]) -> list[FoundChunk]:
    return [
        FoundChunk(
            chunk_id=UUID(str(point.id)),
            score=point.score,
            payload=ChunkPayload.model_validate(point.payload),
        )
        for point in points
    ]


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))
