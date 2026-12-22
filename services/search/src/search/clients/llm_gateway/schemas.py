from pydantic import BaseModel


class EmbeddingsResponse(BaseModel):
    embeddings: list[list[float]]


class RerankItem(BaseModel):
    index: int  # номер документа в запросе
    relevance_score: float


class RerankResponse(BaseModel):
    results: list[RerankItem]
