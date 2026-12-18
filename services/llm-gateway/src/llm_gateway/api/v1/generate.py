from fastapi import APIRouter, HTTPException, Request, status

from llm_gateway.core.config import Settings
from llm_gateway.core.providers.base import LLMProvider, ProviderError
from llm_gateway.schemas.v1.generate import GenerateRequest, GenerateResponse, Usage

router = APIRouter(tags=["generate"])


@router.post("/generate")
async def generate(body: GenerateRequest, request: Request) -> GenerateResponse:
    provider_name, model = body.model.split("/", 1)
    providers: dict[str, LLMProvider] = request.app.state.providers
    provider = providers.get(provider_name)
    if provider is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown provider: {provider_name}")

    settings: Settings = request.app.state.settings
    system = settings.default_system_prompt if body.system is None else body.system

    try:
        result = await provider.generate(model, system, body.prompt)
    except ProviderError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Provider error: {exc}") from exc

    return GenerateResponse(
        model=body.model,
        text=result.text,
        usage=Usage(input_tokens=result.input_tokens, output_tokens=result.output_tokens),
    )
