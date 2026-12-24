from uuid import UUID, uuid4

import pytest
from qdrant_client import AsyncQdrantClient, models

from search.core.constants import BM25_VECTOR, DENSE_VECTOR
from search.storage.bm25 import query_language
from search.storage.chunk_store import ChunkStore
from search.storage.points import chunk_id
from search.storage.records import EmbeddedChunk, VersionMeta


@pytest.fixture
def qdrant() -> AsyncQdrantClient:
    return AsyncQdrantClient(location=":memory:")


@pytest.mark.anyio
async def test_creates_collection_with_both_vectors(qdrant: AsyncQdrantClient) -> None:
    await ChunkStore(qdrant, "chunks", dim=4).ensure_collection()

    info = await qdrant.get_collection("chunks")
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    assert vectors[DENSE_VECTOR].size == 4
    assert vectors[DENSE_VECTOR].distance == models.Distance.COSINE
    sparse_vectors = info.config.params.sparse_vectors
    assert sparse_vectors is not None
    assert sparse_vectors[BM25_VECTOR].modifier == models.Modifier.IDF


@pytest.mark.anyio
async def test_second_call_keeps_existing_collection(qdrant: AsyncQdrantClient) -> None:
    store = ChunkStore(qdrant, "chunks", dim=4)
    await store.ensure_collection()
    await qdrant.upsert(
        "chunks", points=[models.PointStruct(id=1, vector={DENSE_VECTOR: [1.0, 0, 0, 0]})]
    )

    await store.ensure_collection()

    assert (await qdrant.count("chunks")).count == 1


@pytest.mark.anyio
async def test_other_dimension_fails(qdrant: AsyncQdrantClient) -> None:
    await ChunkStore(qdrant, "chunks", dim=4).ensure_collection()

    with pytest.raises(RuntimeError, match="must be rebuilt"):
        await ChunkStore(qdrant, "chunks", dim=8).ensure_collection()


@pytest.mark.anyio
async def test_collection_without_bm25_fails(qdrant: AsyncQdrantClient) -> None:
    dense = models.VectorParams(size=4, distance=models.Distance.COSINE)
    await qdrant.create_collection("chunks", vectors_config={DENSE_VECTOR: dense})

    with pytest.raises(RuntimeError, match="'bm25' vector"):
        await ChunkStore(qdrant, "chunks", dim=4).ensure_collection()


def meta(version_id: UUID, document_id: UUID | None = None) -> VersionMeta:
    return VersionMeta(
        collection_id=uuid4(),
        document_id=document_id or uuid4(),
        version_id=version_id,
        title="RAG intro",
        language="en",
        is_active=True,
    )


def chunks(*texts: str) -> list[EmbeddedChunk]:
    return [EmbeddedChunk(text=text, page=None, vector=[1.0, 0, 0, 0]) for text in texts]


async def version_texts(qdrant: AsyncQdrantClient, version_id: UUID) -> list[str]:
    points, _ = await qdrant.scroll("chunks", limit=100)
    found = [p.payload for p in points if p.payload and p.payload["version_id"] == str(version_id)]
    return [p["text"] for p in sorted(found, key=lambda p: p["chunk_index"])]


@pytest.mark.anyio
async def test_upsert_writes_point_with_deterministic_id(qdrant: AsyncQdrantClient) -> None:
    store = ChunkStore(qdrant, "chunks", dim=4)
    await store.ensure_collection()
    version_id = uuid4()

    await store.upsert_version(meta(version_id), chunks("a", "b"))

    [point] = await qdrant.retrieve("chunks", [str(chunk_id(version_id, 1))], with_vectors=True)
    assert isinstance(point.vector, dict)
    assert point.vector.keys() == {DENSE_VECTOR, BM25_VECTOR}
    assert point.payload is not None
    assert point.payload["version_id"] == str(version_id)
    assert point.payload["chunk_index"] == 1
    assert point.payload["text"] == "b"
    assert point.payload["is_active"] is True


@pytest.mark.anyio
async def test_reindex_with_fewer_chunks_drops_the_tail(qdrant: AsyncQdrantClient) -> None:
    store = ChunkStore(qdrant, "chunks", dim=4)
    await store.ensure_collection()
    version_id, other_version_id = uuid4(), uuid4()
    await store.upsert_version(meta(version_id), chunks("a", "b", "c"))
    await store.upsert_version(meta(other_version_id), chunks("x", "y", "z"))

    await store.upsert_version(meta(version_id), chunks("a2", "b2"))

    assert await version_texts(qdrant, version_id) == ["a2", "b2"]
    assert await version_texts(qdrant, other_version_id) == ["x", "y", "z"]


@pytest.mark.anyio
async def test_delete_version_removes_only_that_version(qdrant: AsyncQdrantClient) -> None:
    store = ChunkStore(qdrant, "chunks", dim=4)
    await store.ensure_collection()
    document_id, version_id, other_version_id = uuid4(), uuid4(), uuid4()
    await store.upsert_version(meta(version_id, document_id), chunks("a", "b"))
    await store.upsert_version(meta(other_version_id, document_id), chunks("x"))

    await store.delete_version(document_id, version_id)

    assert await version_texts(qdrant, version_id) == []
    assert await version_texts(qdrant, other_version_id) == ["x"]


@pytest.mark.anyio
async def test_delete_with_wrong_document_keeps_version(qdrant: AsyncQdrantClient) -> None:
    store = ChunkStore(qdrant, "chunks", dim=4)
    await store.ensure_collection()
    version_id = uuid4()
    await store.upsert_version(meta(version_id), chunks("a"))

    await store.delete_version(uuid4(), version_id)

    assert await version_texts(qdrant, version_id) == ["a"]


@pytest.mark.parametrize(
    ("query", "language"),
    [("What is BERT?", "en"), ("Что такое BERT?", "ru"), ("BERT", "en")],
)
def test_query_language(query: str, language: str) -> None:
    assert query_language(query) == language
