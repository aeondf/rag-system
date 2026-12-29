from typing import Annotated

from fastapi import Depends, Request

from backend.clients.knowledge.client import KnowledgeClient
from backend.clients.llm_gateway.client import LLMGatewayClient
from backend.clients.search.client import SearchClient
from backend.core.config import Settings


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_search(request: Request) -> SearchClient:
    search: SearchClient = request.app.state.search
    return search


def get_llm_gateway(request: Request) -> LLMGatewayClient:
    llm_gateway: LLMGatewayClient = request.app.state.llm_gateway
    return llm_gateway


def get_knowledge(request: Request) -> KnowledgeClient:
    knowledge: KnowledgeClient = request.app.state.knowledge
    return knowledge


SettingsDep = Annotated[Settings, Depends(get_settings)]
SearchDep = Annotated[SearchClient, Depends(get_search)]
LLMGatewayDep = Annotated[LLMGatewayClient, Depends(get_llm_gateway)]
KnowledgeDep = Annotated[KnowledgeClient, Depends(get_knowledge)]
