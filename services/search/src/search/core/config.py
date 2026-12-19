from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    llm_gateway_url: str = "http://llm-gateway:8000"
    llm_gateway_timeout_s: float = 30.0

    embedding_model: str = "routerai/qwen/qwen3-embedding-8b"
    embedding_dim: int = 4096  # размерность векторов embedding_model, меняются вместе

    qdrant_url: str = "http://search-qdrant:6333"
    qdrant_collection: str = "chunks"
