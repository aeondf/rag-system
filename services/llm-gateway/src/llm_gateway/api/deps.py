from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from llm_gateway.core.config import Settings
from llm_gateway.core.providers.base import LLMProvider


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def resolve_provider(request: Request, model: str) -> tuple[LLMProvider, str]:
    """'routerai/qwen/qwen3-embedding-8b' -> (провайдер routerai, 'qwen/qwen3-embedding-8b')."""
    provider_name, model_name = model.split("/", 1)
    providers: dict[str, LLMProvider] = request.app.state.providers
    provider = providers.get(provider_name)
    if provider is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown provider: {provider_name}")
    return provider, model_name


SettingsDep = Annotated[Settings, Depends(get_settings)]
