from fastapi import APIRouter

from backend.api.v1 import rag, retrieve

router = APIRouter(prefix="/v1")
router.include_router(retrieve.router)
router.include_router(rag.router)
