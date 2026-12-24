import re

from backend.clients.search.schemas import FoundChunk
from backend.schemas.v1.rag import Citation


def build_citations(answer: str, chunks: list[FoundChunk]) -> list[Citation]:
    citations = []
    for number in cited_numbers(answer, len(chunks)):
        chunk = chunks[number - 1]
        citations.append(
            Citation(
                number=number,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                page=chunk.page,
                text=chunk.text,
            )
        )
    return citations


def cited_numbers(answer: str, sources_count: int) -> list[int]:
    numbers = [int(number) for number in re.findall(r"\[(\d+)\]", answer)]
    # dict.fromkeys убирает повторы и сохраняет порядок. Номера вне диапазона модель выдумала.
    return [number for number in dict.fromkeys(numbers) if 1 <= number <= sources_count]
