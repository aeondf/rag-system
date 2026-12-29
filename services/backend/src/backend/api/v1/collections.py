from uuid import UUID

from fastapi import APIRouter, status

from backend.api.deps import KnowledgeDep
from backend.schemas.v1.collections import CollectionResponse, CreateCollectionRequest

router = APIRouter(tags=["collections"])


@router.post("/collections", status_code=status.HTTP_201_CREATED)
async def create_collection(
    body: CreateCollectionRequest, knowledge: KnowledgeDep
) -> CollectionResponse:
    collection = await knowledge.create_collection(body.name)
    return CollectionResponse.model_validate(collection)


@router.get("/collections")
async def list_collections(knowledge: KnowledgeDep) -> list[CollectionResponse]:
    collections = await knowledge.list_collections()
    return [CollectionResponse.model_validate(collection) for collection in collections]


@router.delete("/collections/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection(collection_id: UUID, knowledge: KnowledgeDep) -> None:
    await knowledge.delete_collection(collection_id)
