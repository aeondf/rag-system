from uuid import UUID

from fastapi import APIRouter, status

from knowledge.api.deps import DocumentStoreDep
from knowledge.schemas.v1.documents import CreateDocumentRequest, DocumentResponse

router = APIRouter(tags=["documents"])


@router.post("/collections/{collection_id}/documents", status_code=status.HTTP_201_CREATED)
async def create_document(
    collection_id: UUID, body: CreateDocumentRequest, store: DocumentStoreDep
) -> DocumentResponse:
    document = await store.create(collection_id, body.title, body.source_uri)
    return DocumentResponse.model_validate(document)


@router.get("/collections/{collection_id}/documents")
async def list_documents(collection_id: UUID, store: DocumentStoreDep) -> list[DocumentResponse]:
    documents = await store.list_in(collection_id)
    return [DocumentResponse.model_validate(document) for document in documents]


@router.get("/documents/{document_id}")
async def get_document(document_id: UUID, store: DocumentStoreDep) -> DocumentResponse:
    document = await store.get(document_id)
    return DocumentResponse.model_validate(document)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: UUID, store: DocumentStoreDep) -> None:
    await store.delete(document_id)
