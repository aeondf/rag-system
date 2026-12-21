import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import islice, pairwise

import numpy as np

from rag_eval.core.constants import CHUNK_OVERLAP, CHUNK_SIZE, MAX_CHUNK_SIZE, MIN_CHUNK_SIZE
from rag_eval.embedder import embed
from rag_eval.parsers import Page


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None


def chunk_by_size(
    pages: list[Page], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    chunks = []
    for page in pages:
        # Без вычитания overlap последний чанк целиком повторял бы конец предыдущего.
        last_start = max(len(page.text) - overlap, 1)
        for start in range(0, last_start, size - overlap):
            text = page.text[start : start + size].strip()
            if text:
                chunks.append(Chunk(text=text, page=page.number))
    return chunks


def _split_long_tables(text: str, limit: int = MAX_CHUNK_SIZE) -> str:
    def split(match: re.Match[str]) -> str:
        table = match.group()
        if len(table) <= limit:
            return table
        header, *rows = re.findall(r"<tr>.*?</tr>", table, re.DOTALL)
        parts = [header]
        for row in rows:
            if len(parts[-1]) + len(row) > limit:
                parts.append(header)
            parts[-1] += row
        return "\n\n".join(f"<table>{part}</table>" for part in parts)

    return re.sub(r"<table>.*?</table>", split, text, flags=re.DOTALL)


def _join(paragraphs: list[str]) -> str:
    return "\n\n".join(paragraphs)


def _tail(parts: list[str], overlap: int, separator: str) -> list[str]:
    tail: list[str] = []
    for part in reversed(parts):
        if len(separator.join([part, *tail])) > overlap:
            break
        tail.insert(0, part)
    return tail


def chunk_by_paragraphs(
    pages: list[Page], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    chunks = []
    for page in pages:
        current: list[str] = []
        for paragraph in re.split(r"\n\s*\n", _split_long_tables(page.text).strip()):
            is_full = len(_join([*current, paragraph])) > size
            # Короткое начало не сохраняем: оно и так целиком перейдёт в следующий чанк.
            if is_full and len(_join(current)) > overlap:
                chunks.append(Chunk(text=_join(current), page=page.number))
                current = _tail(current, overlap, separator="\n\n")
            current.append(paragraph)
        if text := _join(current):
            chunks.append(Chunk(text=text, page=page.number))
    return chunks


def _split_sentences(text: str) -> list[str]:
    # Границы пустые, символы не теряются: "".join(sentences) даёт исходный текст.
    sentences: list[str] = []
    for paragraph in re.split(r"(?<=\n\n)(?=\S)", text):
        if paragraph.startswith(("<table", "|", "$$")):
            sentences.append(paragraph)
        else:
            sentences += re.split(r"(?<=[.!?]\s)(?=[ЁА-ЯA-Z])", paragraph)
    return [sentence for sentence in sentences if sentence.strip()]


def _similarities(vectors: list[list[float]]) -> list[float]:
    matrix = np.array(vectors)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    similarities: list[float] = (matrix[:-1] * matrix[1:]).sum(axis=1).tolist()
    return similarities


def _split_at_weakest_link(
    sentences: list[str], similarities: list[float], size: int, min_size: int
) -> list[list[str]]:
    if len(sentences) == 1 or len("".join(sentences)) <= size:
        return [sentences]

    cuts = range(1, len(sentences))
    balanced = [
        cut
        for cut in cuts
        if min(len("".join(sentences[:cut])), len("".join(sentences[cut:]))) >= min_size
    ]
    cut = min(balanced or cuts, key=lambda cut: similarities[cut - 1])

    left = _split_at_weakest_link(sentences[:cut], similarities[: cut - 1], size, min_size)
    right = _split_at_weakest_link(sentences[cut:], similarities[cut:], size, min_size)
    return left + right


def chunk_by_semantics(
    pages: list[Page],
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_size: int = MIN_CHUNK_SIZE,
    embed: Callable[[list[str]], list[list[float]]] = embed,
) -> list[Chunk]:
    sentences_by_page = [_split_sentences(_split_long_tables(page.text)) for page in pages]
    vectors = iter(embed([s.strip() for sentences in sentences_by_page for s in sentences]))

    chunks = []
    for page, sentences in zip(pages, sentences_by_page, strict=True):
        if not sentences:
            continue
        similarities = _similarities(list(islice(vectors, len(sentences))))
        groups = _split_at_weakest_link(sentences, similarities, size, min_size)
        for previous, group in pairwise([[], *groups]):
            text = "".join([*_tail(previous, overlap, separator=""), *group]).strip()
            chunks.append(Chunk(text=text, page=page.number))
    return chunks


CHUNKERS: dict[str, Callable[[list[Page]], list[Chunk]]] = {
    "size": chunk_by_size,
    "paragraphs": chunk_by_paragraphs,
    "semantics": chunk_by_semantics,
    "semantics_no_overlap": partial(chunk_by_semantics, overlap=0),
}
