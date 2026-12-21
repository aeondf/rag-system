import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx2

from rag_eval.chunker import CHUNKERS
from rag_eval.core.constants import INDEX_ATTEMPTS, INDEX_WORKERS, MANIFEST_PATH, SEARCH_URL
from rag_eval.corpus import CorpusDocument, load_corpus
from rag_eval.parsed import load_pages, pages_path


def collection_id(parser_name: str, chunker_name: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"eval:{parser_name}:{chunker_name}")


def index_document(document: CorpusDocument, parser_name: str, chunker_name: str) -> int:
    chunks = CHUNKERS[chunker_name](load_pages(pages_path(parser_name, document.slug)))
    version_id = uuid5(document.document_id, f"{parser_name}:{chunker_name}")
    url = f"{SEARCH_URL}/v1/index/documents/{document.document_id}/versions/{version_id}"
    body = {
        "collection_id": str(collection_id(parser_name, chunker_name)),
        "title": document.title,
        "language": document.language,
        "is_active": True,
        "chunks": [{"text": chunk.text, "page": chunk.page} for chunk in chunks],
    }
    for _ in range(INDEX_ATTEMPTS):
        response = httpx2.put(url, json=body, timeout=900)
        # 502 значит, что эмбеддер не ответил вовремя. Запись идемпотентна, повторять безопасно.
        if response.status_code != httpx2.codes.BAD_GATEWAY:
            break
    response.raise_for_status()
    print(f"{document.slug}: {len(chunks)} чанков", flush=True)
    return len(chunks)


def main(parser_name: str, chunker_name: str) -> None:
    index = partial(index_document, parser_name=parser_name, chunker_name=chunker_name)
    with ThreadPoolExecutor(INDEX_WORKERS) as pool:
        total = sum(pool.map(index, load_corpus(MANIFEST_PATH)))
    print(f"Итого {total} чанков")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
