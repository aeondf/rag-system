import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import mineru
import pymupdf4llm
from docling.document_converter import DocumentConverter
from mineru.render import render_markdown


@dataclass(frozen=True)
class Page:
    number: int | None
    text: str


def parse_with_pymupdf(path: Path) -> list[Page]:
    chunks = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    return [
        Page(
            number=chunk["metadata"]["page_number"],
            text=chunk["text"],
        )
        for chunk in chunks
    ]


@cache
def _docling_converter() -> DocumentConverter:
    return DocumentConverter()


def parse_with_docling(path: Path) -> list[Page]:
    document = _docling_converter().convert(path).document
    return [
        Page(
            number=number,
            text=document.export_to_markdown(page_no=number, compact_tables=True),
        )
        for number in document.pages
    ]


def parse_with_mineru(path: Path) -> list[Page]:
    document = mineru.parse(path, tier="standard").middle_json
    return [
        Page(
            number=page.page_idx + 1,
            text=render_markdown(
                document.model_copy(update={"pages": [page]}),
                # По умолчанию рисунки вставляются в текст целиком, в base64.
                image_renderer=lambda _: "",
            ),
        )
        for page in document.pages
    ]


def read_text(path: Path) -> list[Page]:
    # Чанкеры ждут между абзацами пустую строку, как в markdown.
    text = re.sub(r"\n+", "\n\n", path.read_text(encoding="utf-8"))
    return [Page(number=None, text=text)]


PARSERS: dict[str, Callable[[Path], list[Page]]] = {
    "pymupdf": parse_with_pymupdf,
    "docling": parse_with_docling,
    "mineru": parse_with_mineru,
}
