import asyncio

from fastapi import APIRouter, Request

from llm_gateway.api.deps import resolve_provider
from llm_gateway.core.config import Settings
from llm_gateway.schemas.v1.generate import GenerateRequest, GenerateResponse, Usage

router = APIRouter(tags=["generate"])


@router.post("/generate")
async def generate(body: GenerateRequest, request: Request) -> GenerateResponse:
    provider, model = resolve_provider(request, body.model)
    settings: Settings = request.app.state.settings
    system = settings.default_system_prompt if body.system is None else body.system

    async with asyncio.timeout(settings.generate_timeout_s):
        result = await provider.generate(model, system, body.prompt)

    return GenerateResponse(
        model=body.model,
        text=result.text,
        usage=Usage(input_tokens=result.input_tokens, output_tokens=result.output_tokens),
    )
