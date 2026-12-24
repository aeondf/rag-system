from fastapi import APIRouter

from backend.api.deps import SearchDep
from backend.schemas.v1.retrieve import RetrievedChunk, RetrieveRequest, RetrieveResponse

router = APIRouter(tags=["retrieve"])


@router.post("/retrieve")
async def retrieve(body: RetrieveRequest, search: SearchDep) -> RetrieveResponse:
    found = await search.search(body.query, body.collection_ids, body.top_k)

    return RetrieveResponse(
        reranked=found.reranked,
        results=[
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                page=chunk.page,
                score=chunk.score,
                text=chunk.text,
            )
            for chunk in found.results
        ],
    )
