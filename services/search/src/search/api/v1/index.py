from itertools import batched
from uuid import UUID

from fastapi import APIRouter, status

from search.api.deps import ChunkStoreDep, LLMGatewayDep, SettingsDep
from search.schemas.v1.index import IndexVersionRequest, IndexVersionResponse
from search.storage.records import EmbeddedChunk, VersionMeta

router = APIRouter(tags=["index"])


@router.put("/index/documents/{document_id}/versions/{version_id}")
async def index_version(
    document_id: UUID,
    version_id: UUID,
    body: IndexVersionRequest,
    settings: SettingsDep,
    gateway: LLMGatewayDep,
    store: ChunkStoreDep,
) -> IndexVersionResponse:
    texts = [chunk.text for chunk in body.chunks]
    vectors: list[list[float]] = []
    for batch in batched(texts, settings.embedding_batch_size, strict=False):
        vectors += await gateway.embed(settings.embedding_model, list(batch))

    meta = VersionMeta(
        collection_id=body.collection_id,
        document_id=document_id,
        version_id=version_id,
        title=body.title,
        language=body.language,
        is_active=body.is_active,
    )
    chunks = [
        EmbeddedChunk(text=chunk.text, page=chunk.page, vector=vector)
        for chunk, vector in zip(body.chunks, vectors, strict=True)
    ]
    await store.upsert_version(meta, chunks)

    return IndexVersionResponse(indexed_chunks=len(chunks))


@router.delete(
    "/index/documents/{document_id}/versions/{version_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_version(document_id: UUID, version_id: UUID, store: ChunkStoreDep) -> None:
    await store.delete_version(document_id, version_id)
