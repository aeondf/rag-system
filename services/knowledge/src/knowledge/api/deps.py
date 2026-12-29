from typing import Annotated

from fastapi import Depends, Request

from knowledge.storage.collection_store import CollectionStore
from knowledge.storage.document_store import DocumentStore
from knowledge.storage.file_store import FileStore
from knowledge.storage.version_store import VersionStore


def get_collection_store(request: Request) -> CollectionStore:
    store: CollectionStore = request.app.state.collection_store
    return store


def get_document_store(request: Request) -> DocumentStore:
    store: DocumentStore = request.app.state.document_store
    return store


def get_version_store(request: Request) -> VersionStore:
    store: VersionStore = request.app.state.version_store
    return store


def get_file_store(request: Request) -> FileStore:
    store: FileStore = request.app.state.file_store
    return store


CollectionStoreDep = Annotated[CollectionStore, Depends(get_collection_store)]
DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]
VersionStoreDep = Annotated[VersionStore, Depends(get_version_store)]
FileStoreDep = Annotated[FileStore, Depends(get_file_store)]
