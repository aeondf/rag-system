from rag_eval.chunker import CHUNKERS
from rag_eval.core.constants import MAIN_CHUNKER, MAIN_PARSER
from rag_eval.golden import Evidence
from rag_eval.parsed import load_pages, pages_path


def reference_text(evidence: Evidence) -> str:
    # Цитата бывает строкой таблицы, без текста вокруг судья её не поймёт.
    chunks = CHUNKERS[MAIN_CHUNKER](load_pages(pages_path(MAIN_PARSER, evidence.slug)))
    return next(chunk.text for chunk in chunks if evidence.is_in(chunk.text))
