import asyncio
import hashlib
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from knowledge.core.config import Settings
from knowledge.storage.s3 import open_s3_client

PDF = b"%PDF-1.7 test"


@pytest.fixture
def document_id(client: TestClient) -> str:
    collection = client.post("/v1/collections", json={"name": "ML articles"}).json()
    url = f"/v1/collections/{collection['id']}/documents"
    document_id: str = client.post(url, json={"title": "HyDE"}).json()["id"]
    return document_id


async def stored_file(settings: Settings, key: str) -> tuple[bytes, str]:
    async with open_s3_client(settings) as s3:
        response = await s3.get_object(Bucket=settings.s3_bucket, Key=key)
        return await response["Body"].read(), response["ContentType"]


def test_upload_stores_file_and_version(
    client: TestClient, settings: Settings, document_id: str
) -> None:
    files = {"file": ("hyde.pdf", PDF, "application/pdf")}

    response = client.post(f"/v1/documents/{document_id}/versions", files=files)

    assert response.status_code == 201
    version = response.json()
    sha256 = hashlib.sha256(PDF).hexdigest()
    assert version["document_id"] == document_id
    assert version["sha256"] == sha256
    assert version["size_bytes"] == len(PDF)
    assert asyncio.run(stored_file(settings, f"{document_id}/{sha256}")) == (PDF, "application/pdf")


def test_same_file_twice_returns_same_version(client: TestClient, document_id: str) -> None:
    url = f"/v1/documents/{document_id}/versions"
    files = {"file": ("hyde.pdf", PDF, "application/pdf")}
    first = client.post(url, files=files)

    second = client.post(url, files=files)

    assert second.status_code == 200
    assert second.json() == first.json()
    assert client.get(url).json() == [first.json()]


def test_changed_file_becomes_new_version(client: TestClient, document_id: str) -> None:
    url = f"/v1/documents/{document_id}/versions"

    versions = [
        client.post(url, files={"file": ("hyde.pdf", content, "application/pdf")}).json()
        for content in [PDF, PDF + b" v2"]
    ]

    assert versions[0]["id"] != versions[1]["id"]
    assert client.get(url).json() == versions


def test_missing_or_deleted_document_returns_404(client: TestClient, document_id: str) -> None:
    client.delete(f"/v1/documents/{document_id}")

    for missing_id in [document_id, uuid4()]:
        files = {"file": ("hyde.pdf", PDF, "application/pdf")}
        url = f"/v1/documents/{missing_id}/versions"
        assert client.post(url, files=files).status_code == 404
        assert client.get(url).status_code == 404


@pytest.mark.parametrize(
    ("content", "mime_type", "status_code"),
    [(PDF, "image/png", 415), (b"", "application/pdf", 422), (PDF * 2, "application/pdf", 413)],
)
def test_bad_file_rejected(
    client: TestClient,
    document_id: str,
    monkeypatch: pytest.MonkeyPatch,
    content: bytes,
    mime_type: str,
    status_code: int,
) -> None:
    monkeypatch.setattr("knowledge.api.uploads.MAX_FILE_BYTES", len(PDF))

    files = {"file": ("file", content, mime_type)}
    response = client.post(f"/v1/documents/{document_id}/versions", files=files)

    assert response.status_code == status_code
