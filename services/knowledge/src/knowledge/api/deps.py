from typing import Annotated

from fastapi import Depends, Request

from knowledge.storage.collection_store import CollectionStore
from knowledge.storage.document_store import DocumentStore


def get_collection_store(request: Request) -> CollectionStore:
    store: CollectionStore = request.app.state.collection_store
    return store


def get_document_store(request: Request) -> DocumentStore:
    store: DocumentStore = request.app.state.document_store
    return store


CollectionStoreDep = Annotated[CollectionStore, Depends(get_collection_store)]
DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]
