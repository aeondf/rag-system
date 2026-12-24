import asyncio

from fastapi import APIRouter, Request

from llm_gateway.api.deps import resolve_provider
from llm_gateway.core.config import Settings
from llm_gateway.schemas.v1.rerank import RerankItem, RerankRequest, RerankResponse

router = APIRouter(tags=["rerank"])


@router.post("/rerank")
async def rerank(body: RerankRequest, request: Request) -> RerankResponse:
    provider, model = resolve_provider(request, body.model)
    settings: Settings = request.app.state.settings

    async with asyncio.timeout(settings.rerank_timeout_s):
        hits = await provider.rerank(model, body.query, body.documents, body.top_n)

    return RerankResponse(
        model=body.model,
        results=[RerankItem(index=h.index, relevance_score=h.relevance_score) for h in hits],
    )
