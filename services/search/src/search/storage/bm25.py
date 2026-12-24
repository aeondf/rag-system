import re

from qdrant_client import models


def bm25_document(text: str, language: str) -> models.Document:
    # Вектор считает сам Qdrant. Если не передать language, стеммер будет английский.
    return models.Document(
        text=text, model="qdrant/bm25", options=models.Bm25Config(language=language)
    )


def query_language(query: str) -> str:
    # Русские вопросы полны английских терминов, поэтому хватает одной буквы кириллицы.
    return "ru" if re.search(r"[\u0400-\u04FF]", query) else "en"
