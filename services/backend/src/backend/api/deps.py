from typing import Annotated

from fastapi import Depends, Request

from backend.clients.search.client import SearchClient


def get_search(request: Request) -> SearchClient:
    search: SearchClient = request.app.state.search
    return search


SearchDep = Annotated[SearchClient, Depends(get_search)]
