"""API v1. Роутеры сущностей (chat, embeddings, rerank) подключаются к router здесь."""

from fastapi import APIRouter

router = APIRouter(prefix="/v1")
