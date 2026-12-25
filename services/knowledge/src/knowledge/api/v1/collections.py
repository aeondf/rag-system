from uuid import UUID

from fastapi import APIRouter, status

from knowledge.api.deps import CollectionStoreDep
from knowledge.schemas.v1.collections import CollectionResponse, CreateCollectionRequest

router = APIRouter(tags=["collections"])


@router.post("/collections", status_code=status.HTTP_201_CREATED)
async def create_collection(
    body: CreateCollectionRequest, store: CollectionStoreDep
) -> CollectionResponse:
    collection = await store.create(body.name)
    return CollectionResponse.model_validate(collection)


@router.get("/collections")
async def list_collections(store: CollectionStoreDep) -> list[CollectionResponse]:
    collections = await store.list_all()
    return [CollectionResponse.model_validate(collection) for collection in collections]


@router.delete("/collections/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection(collection_id: UUID, store: CollectionStoreDep) -> None:
    await store.delete(collection_id)
