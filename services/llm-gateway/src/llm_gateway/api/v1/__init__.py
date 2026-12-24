from fastapi import APIRouter

from llm_gateway.api.v1 import embeddings, generate, generate_stream, rerank

router = APIRouter(prefix="/v1")
router.include_router(generate.router)
router.include_router(generate_stream.router)
router.include_router(embeddings.router)
router.include_router(rerank.router)
