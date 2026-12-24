from fastapi import APIRouter

from backend.api.v1 import retrieve

router = APIRouter(prefix="/v1")
router.include_router(retrieve.router)
