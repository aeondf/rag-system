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
    if body.mode == "bm25":
        found = await store.search_bm25(body.query, body.collection_ids, body.top_k)
    else:
        [vector] = await gateway.embed(settings.embedding_model, [body.query])
        if body.mode == "dense":
            found = await store.search_dense(vector, body.collection_ids, body.top_k)
        else:
            found = await store.search_hybrid(body.query, vector, body.collection_ids, body.top_k)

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
