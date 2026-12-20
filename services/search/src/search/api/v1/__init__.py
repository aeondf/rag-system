from fastapi import APIRouter

from search.api.v1 import index

router = APIRouter(prefix="/v1")
router.include_router(index.router)
