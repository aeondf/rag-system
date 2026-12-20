from fastapi import APIRouter

from search.api.v1 import index, search

router = APIRouter(prefix="/v1")
router.include_router(index.router)
router.include_router(search.router)
