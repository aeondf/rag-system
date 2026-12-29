from fastapi import APIRouter

from backend.api.v1 import collections, documents, rag, retrieve, versions

router = APIRouter(prefix="/v1")
router.include_router(retrieve.router)
router.include_router(rag.router)
router.include_router(collections.router)
router.include_router(documents.router)
router.include_router(versions.router)
