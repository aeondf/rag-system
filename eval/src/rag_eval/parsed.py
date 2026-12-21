import re
from pathlib import Path

from pydantic import TypeAdapter

from rag_eval.core.constants import PARSED_DIR
from rag_eval.parsers import Page

_PAGES = TypeAdapter(list[Page])


def pages_path(parser_name: str, slug: str) -> Path:
    return PARSED_DIR / parser_name / f"{slug}.json"


def save_pages(path: Path, pages: list[Page]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PAGES.dump_json(pages, indent=2))


def load_pages(path: Path) -> list[Page]:
    # MinerU оборачивает сноски в теги для оформления, поиску они мешают.
    return [
        Page(number=page.number, text=re.sub(r"</?(?:small|span)\b[^>]*>", "", page.text))
        for page in _PAGES.validate_json(path.read_bytes())
    ]
