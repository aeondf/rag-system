from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import httpx2

from rag_eval.core.constants import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_WORKERS,
    LLM_GATEWAY_URL,
)


def _embed_batch(texts: tuple[str, ...]) -> list[list[float]]:
    response = httpx2.post(
        f"{LLM_GATEWAY_URL}/v1/embeddings",
        json={"model": EMBEDDING_MODEL, "texts": texts},
        timeout=60,
    )
    response.raise_for_status()
    vectors: list[list[float]] = response.json()["embeddings"]
    return vectors


# Пул общий для всех документов: сколько бы их ни шло сразу, запросов не больше EMBEDDING_WORKERS.
_POOL = ThreadPoolExecutor(EMBEDDING_WORKERS)


def embed(texts: list[str]) -> list[list[float]]:
    batches = _POOL.map(_embed_batch, batched(texts, EMBEDDING_BATCH_SIZE, strict=False))
    return [vector for batch in batches for vector in batch]
