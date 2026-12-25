from fastapi import APIRouter

from knowledge.api.v1 import collections, documents

router = APIRouter(prefix="/v1")
router.include_router(collections.router)
router.include_router(documents.router)
