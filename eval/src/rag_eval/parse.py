import sys
from time import perf_counter

from rag_eval.core.constants import DATA_DIR, MANIFEST_PATH
from rag_eval.corpus import load_corpus
from rag_eval.parsed import pages_path, save_pages
from rag_eval.parsers import PARSERS, read_text


def main(parser_name: str) -> None:
    for document in load_corpus(MANIFEST_PATH):
        output = pages_path(parser_name, document.slug)
        if output.exists():
            continue

        source = DATA_DIR / document.path
        parse = read_text if source.suffix == ".txt" else PARSERS[parser_name]

        started = perf_counter()
        pages = parse(source)
        seconds = perf_counter() - started

        save_pages(output, pages)
        print(f"{document.slug}: {len(pages)} стр. за {seconds:.0f} сек", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
