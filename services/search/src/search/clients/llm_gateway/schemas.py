from pydantic import BaseModel


class EmbeddingsResponse(BaseModel):
    embeddings: list[list[float]]
