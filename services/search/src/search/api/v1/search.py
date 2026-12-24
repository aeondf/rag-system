import logging
from dataclasses import replace

from fastapi import APIRouter

from search.api.deps import ChunkStoreDep, LLMGatewayDep, SettingsDep
from search.clients.llm_gateway.errors import LLMGatewayError
from search.core.constants import RERANK_CANDIDATES
from search.schemas.v1.search import SearchHit, SearchRequest, SearchResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["search"])


@router.post("/search")
async def search(
    body: SearchRequest,
    settings: SettingsDep,
    gateway: LLMGatewayDep,
    store: ChunkStoreDep,
) -> SearchResponse:
    limit = max(body.top_k, RERANK_CANDIDATES) if body.rerank else body.top_k

    if body.mode == "bm25":
        found = await store.search_bm25(body.query, body.collection_ids, limit)
    else:
        [vector] = await gateway.embed(settings.embedding_model, [body.query])
        if body.mode == "dense":
            found = await store.search_dense(vector, body.collection_ids, limit)
        else:
            found = await store.search_hybrid(body.query, vector, body.collection_ids, limit)

    reranked = False
    if body.rerank and found:
        texts = [chunk.payload.text for chunk in found]
        try:
            items = await gateway.rerank(settings.rerank_model, body.query, texts, body.top_k)
        except LLMGatewayError as exc:
            logger.warning("Rerank failed, results keep the search order: %s", exc)
            found = found[: body.top_k]
        else:
            found = [replace(found[item.index], score=item.relevance_score) for item in items]
            reranked = True

    return SearchResponse(
        reranked=reranked,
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
        ],
    )
