import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, fields
from functools import partial
from statistics import mean
from uuid import UUID

import httpx2

from rag_eval.core.constants import (
    EMBEDDING_WORKERS,
    GOLDEN_PATH,
    MANIFEST_PATH,
    SEARCH_TOP_K,
    SEARCH_URL,
)
from rag_eval.corpus import CorpusDocument, load_corpus
from rag_eval.golden import GoldenQuestion, load_golden
from rag_eval.index import collection_id
from rag_eval.metrics import Hit, Scores, find_rank, score


def search(question: str, parser_name: str, chunker_name: str) -> list[Hit]:
    response = httpx2.post(
        f"{SEARCH_URL}/v1/search",
        json={
            "query": question,
            "collection_ids": [str(collection_id(parser_name, chunker_name))],
            "top_k": SEARCH_TOP_K,
        },
        timeout=120,
    )
    response.raise_for_status()
    return [Hit(UUID(hit["document_id"]), hit["text"]) for hit in response.json()["results"]]


def evaluate_question(
    question: GoldenQuestion,
    documents: dict[str, CorpusDocument],
    parser_name: str,
    chunker_name: str,
) -> Scores:
    hits = search(question.question, parser_name, chunker_name)
    ranks = [find_rank(item, documents[item.slug], hits) for item in question.evidence]
    return score(ranks, hits)


def main(parser_name: str, chunker_names: list[str]) -> None:
    documents = {document.slug: document for document in load_corpus(MANIFEST_PATH)}
    questions = load_golden(GOLDEN_PATH)

    print("| chunker | " + " | ".join(field.name for field in fields(Scores)) + " |")
    print("|---" * (len(fields(Scores)) + 1) + "|")
    for chunker_name in chunker_names:
        evaluate = partial(
            evaluate_question,
            documents=documents,
            parser_name=parser_name,
            chunker_name=chunker_name,
        )
        with ThreadPoolExecutor(EMBEDDING_WORKERS) as pool:
            results = list(pool.map(evaluate, questions))
        means = [mean(values) for values in zip(*map(astuple, results), strict=True)]
        print(f"| {chunker_name} | " + " | ".join(f"{value:.3f}" for value in means) + " |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
