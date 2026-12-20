from typing import Annotated

from fastapi import Depends, Request

from search.clients.llm_gateway.client import LLMGatewayClient
from search.core.config import Settings
from search.storage.chunk_store import ChunkStore


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_llm_gateway(request: Request) -> LLMGatewayClient:
    gateway: LLMGatewayClient = request.app.state.llm_gateway
    return gateway


def get_chunk_store(request: Request) -> ChunkStore:
    store: ChunkStore = request.app.state.chunk_store
    return store


SettingsDep = Annotated[Settings, Depends(get_settings)]
LLMGatewayDep = Annotated[LLMGatewayClient, Depends(get_llm_gateway)]
ChunkStoreDep = Annotated[ChunkStore, Depends(get_chunk_store)]
