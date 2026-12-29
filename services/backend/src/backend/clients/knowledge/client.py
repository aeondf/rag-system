from typing import Any, BinaryIO
from uuid import UUID

import httpx2
from pydantic import TypeAdapter

from backend.clients.knowledge.errors import knowledge_errors
from backend.clients.knowledge.schemas import Collection, Document, DocumentVersion

_COLLECTIONS = TypeAdapter(list[Collection])
_DOCUMENTS = TypeAdapter(list[Document])
_VERSIONS = TypeAdapter(list[DocumentVersion])


class KnowledgeClient:
    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def create_collection(self, name: str) -> Collection:
        with knowledge_errors():
            response = await self._send("POST", "/v1/collections", json={"name": name})
            return Collection.model_validate_json(response.content)

    async def list_collections(self) -> list[Collection]:
        with knowledge_errors():
            response = await self._send("GET", "/v1/collections")
            return _COLLECTIONS.validate_json(response.content)

    async def delete_collection(self, collection_id: UUID) -> None:
        with knowledge_errors():
            await self._send("DELETE", f"/v1/collections/{collection_id}")

    async def create_document(
        self, collection_id: UUID, title: str, source_uri: str | None
    ) -> Document:
        body = {"title": title, "source_uri": source_uri}
        with knowledge_errors():
            response = await self._send(
                "POST", f"/v1/collections/{collection_id}/documents", json=body
            )
            return Document.model_validate_json(response.content)

    async def list_documents(self, collection_id: UUID) -> list[Document]:
        with knowledge_errors():
            response = await self._send("GET", f"/v1/collections/{collection_id}/documents")
            return _DOCUMENTS.validate_json(response.content)

    async def get_document(self, document_id: UUID) -> Document:
        with knowledge_errors():
            response = await self._send("GET", f"/v1/documents/{document_id}")
            return Document.model_validate_json(response.content)

    async def delete_document(self, document_id: UUID) -> None:
        with knowledge_errors():
            await self._send("DELETE", f"/v1/documents/{document_id}")

    async def upload_version(
        self, document_id: UUID, content: BinaryIO, mime_type: str
    ) -> tuple[DocumentVersion, bool]:
        files = {"file": ("file", content, mime_type)}
        with knowledge_errors():
            response = await self._send(
                "POST", f"/v1/documents/{document_id}/versions", files=files
            )
            version = DocumentVersion.model_validate_json(response.content)
            return version, response.status_code == httpx2.codes.CREATED

    async def list_versions(self, document_id: UUID) -> list[DocumentVersion]:
        with knowledge_errors():
            response = await self._send("GET", f"/v1/documents/{document_id}/versions")
            return _VERSIONS.validate_json(response.content)

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx2.Response:
        response = await self._http.request(method, url, **kwargs)
        return response.raise_for_status()
