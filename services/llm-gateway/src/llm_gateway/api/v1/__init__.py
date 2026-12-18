from fastapi import APIRouter

from llm_gateway.api.v1 import generate

router = APIRouter(prefix="/v1")
router.include_router(generate.router)
