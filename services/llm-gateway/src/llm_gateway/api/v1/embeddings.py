import asyncio

from fastapi import APIRouter, Request

from llm_gateway.api.deps import SettingsDep, resolve_provider
from llm_gateway.schemas.v1.embeddings import (
    EmbeddingsRequest,
    EmbeddingsResponse,
    EmbeddingsUsage,
)

router = APIRouter(tags=["embeddings"])


@router.post("/embeddings")
async def embeddings(
    body: EmbeddingsRequest, request: Request, settings: SettingsDep
) -> EmbeddingsResponse:
    provider, model = resolve_provider(request, body.model)

    async with asyncio.timeout(settings.embeddings_timeout_s):
        result = await provider.embed(model, body.texts)

    return EmbeddingsResponse(
        model=body.model,
        embeddings=result.vectors,
        usage=EmbeddingsUsage(input_tokens=result.input_tokens),
    )
