import json
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from fakes import FakeKnowledgeServer
from fastapi.testclient import TestClient

ID = str(uuid4())
CREATED_AT = "2026-12-29T11:48:42Z"
COLLECTION = {"id": ID, "name": "ML articles", "created_at": CREATED_AT}
DOCUMENT = {
    "id": ID,
    "collection_id": ID,
    "title": "HyDE",
    "source_uri": None,
    "active_version_id": None,
    "created_at": CREATED_AT,
}
VERSION = {
    "id": ID,
    "document_id": ID,
    "sha256": "3b4e8b0c",
    "mime_type": "application/pdf",
    "size_bytes": 8,
    "created_at": CREATED_AT,
}


@pytest.mark.parametrize(
    ("method", "url", "body", "status_code", "answer"),
    [
        ("POST", "/v1/collections", {"name": "ML articles"}, 201, COLLECTION),
        ("GET", "/v1/collections", None, 200, [COLLECTION]),
        ("DELETE", f"/v1/collections/{ID}", None, 204, None),
        (
            "POST",
            f"/v1/collections/{ID}/documents",
            {"title": "HyDE", "source_uri": None},
            201,
            DOCUMENT,
        ),
        ("GET", f"/v1/collections/{ID}/documents", None, 200, [DOCUMENT]),
        ("GET", f"/v1/documents/{ID}", None, 200, DOCUMENT),
        ("DELETE", f"/v1/documents/{ID}", None, 204, None),
        ("GET", f"/v1/documents/{ID}/versions", None, 200, [VERSION]),
    ],
)
def test_request_goes_to_knowledge_and_back(
    client: TestClient,
    knowledge: FakeKnowledgeServer,
    method: str,
    url: str,
    body: Any,
    status_code: int,
    answer: Any,
) -> None:
    knowledge.response = httpx2.Response(status_code, json=answer)

    response = client.request(method, url, json=body)

    assert response.status_code == status_code
    assert (response.json() if response.content else None) == answer
    [request] = knowledge.requests
    assert (request.method, request.url.path) == (method, url)
    assert (json.loads(request.content) if request.content else None) == body


@pytest.mark.parametrize("status_code", [201, 200])
def test_upload_forwards_file_and_status(
    client: TestClient, knowledge: FakeKnowledgeServer, status_code: int
) -> None:
    knowledge.response = httpx2.Response(status_code, json=VERSION)
    files = {"file": ("hyde.pdf", b"%PDF-1.7", "application/pdf")}

    response = client.post(f"/v1/documents/{ID}/versions", files=files)

    assert response.status_code == status_code
    assert response.json() == VERSION
    [request] = knowledge.requests
    assert b"Content-Type: application/pdf\r\n\r\n%PDF-1.7\r\n" in request.content


def test_rejection_is_passed_to_client(client: TestClient, knowledge: FakeKnowledgeServer) -> None:
    knowledge.response = httpx2.Response(404, json={"detail": "Document not found"})

    response = client.get(f"/v1/documents/{ID}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


def test_failure_hides_details(client: TestClient, knowledge: FakeKnowledgeServer) -> None:
    knowledge.response = httpx2.Response(500, text="postgresql://knowledge:5432 is down")
    failed = client.get("/v1/collections")
    knowledge.error = httpx2.ConnectTimeout("knowledge:8000")
    unreachable = client.get("/v1/collections")

    for response in [failed, unreachable]:
        assert response.status_code == 502
        assert response.json() == {"detail": "Knowledge base is unavailable"}
