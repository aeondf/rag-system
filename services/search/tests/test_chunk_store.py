import pytest
from qdrant_client import AsyncQdrantClient, models

from search.core.constants import DENSE_VECTOR
from search.storage.chunk_store import ChunkStore


@pytest.fixture
def qdrant() -> AsyncQdrantClient:
    return AsyncQdrantClient(location=":memory:")


@pytest.mark.anyio
async def test_creates_collection_with_dense_vector(qdrant: AsyncQdrantClient) -> None:
    await ChunkStore(qdrant, "chunks", dim=4).ensure_collection()

    info = await qdrant.get_collection("chunks")
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    assert vectors[DENSE_VECTOR].size == 4
    assert vectors[DENSE_VECTOR].distance == models.Distance.COSINE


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
