from fastapi import APIRouter

from search.api.deps import ChunkStoreDep, LLMGatewayDep, SettingsDep
from search.schemas.v1.search import SearchHit, SearchRequest, SearchResponse

router = APIRouter(tags=["search"])


@router.post("/search")
async def search(
    body: SearchRequest,
    settings: SettingsDep,
    gateway: LLMGatewayDep,
    store: ChunkStoreDep,
) -> SearchResponse:
    [vector] = await gateway.embed(settings.embedding_model, [body.query])

    found = await store.search(vector, body.collection_ids, body.top_k)

    return SearchResponse(
        results=[
            SearchHit(
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                text=chunk.payload.text,
                collection_id=chunk.payload.collection_id,
                document_id=chunk.payload.document_id,
                version_id=chunk.payload.version_id,
                title=chunk.payload.title,
                page=chunk.payload.page,
                chunk_index=chunk.payload.chunk_index,
            )
            for chunk in found
        ]
    )
