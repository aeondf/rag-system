import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, fields
from functools import partial
from itertools import product
from statistics import mean
from uuid import UUID

import httpx2

from rag_eval.core.constants import (
    GOLDEN_PATH,
    MANIFEST_PATH,
    SEARCH_TOP_K,
    SEARCH_URL,
    SEARCH_VARIANTS,
    SEARCH_WORKERS,
)
from rag_eval.corpus import CorpusDocument, load_corpus
from rag_eval.golden import GoldenQuestion, load_golden
from rag_eval.index import collection_id
from rag_eval.metrics import Hit, Scores, find_rank, score


def search(question: str, parser_name: str, chunker_name: str, variant: str) -> list[Hit]:
    response = httpx2.post(
        f"{SEARCH_URL}/v1/search",
        json={
            "query": question,
            "collection_ids": [str(collection_id(parser_name, chunker_name))],
            "top_k": SEARCH_TOP_K,
            **SEARCH_VARIANTS[variant],
        },
        timeout=120,
    )
    response.raise_for_status()
    body = response.json()
    if SEARCH_VARIANTS[variant]["rerank"] and body["results"] and not body["reranked"]:
        raise RuntimeError("search answered without the reranker, the metrics would be wrong")
    return [Hit(UUID(hit["document_id"]), hit["text"]) for hit in body["results"]]


def evaluate_question(
    question: GoldenQuestion,
    documents: dict[str, CorpusDocument],
    parser_name: str,
    chunker_name: str,
    variant: str,
) -> Scores:
    hits = search(question.question, parser_name, chunker_name, variant)
    ranks = [find_rank(item, documents[item.slug], hits) for item in question.evidence]
    return score(ranks, hits)


def same_language(question: GoldenQuestion, documents: dict[str, CorpusDocument]) -> bool:
    return all(documents[item.slug].language == question.language for item in question.evidence)


def main(parser_name: str, chunker_names: list[str]) -> None:
    documents = {document.slug: document for document in load_corpus(MANIFEST_PATH)}
    questions = load_golden(GOLDEN_PATH)

    groups = {
        "all": questions,
        "same language": [q for q in questions if same_language(q, documents)],
        "other language": [q for q in questions if not same_language(q, documents)],
    }

    columns = ["chunker", "search", "questions", *(field.name for field in fields(Scores))]
    print("| " + " | ".join(columns) + " |")
    print("|---" * len(columns) + "|")
    for chunker_name, variant in product(chunker_names, SEARCH_VARIANTS):
        evaluate = partial(
            evaluate_question,
            documents=documents,
            parser_name=parser_name,
            chunker_name=chunker_name,
            variant=variant,
        )
        with ThreadPoolExecutor(SEARCH_WORKERS) as pool:
            results = pool.map(evaluate, questions)
            scores = {q.id: result for q, result in zip(questions, results, strict=True)}
        for group, members in groups.items():
            rows = [astuple(scores[q.id]) for q in members]
            means = [f"{mean(values):.2f}" for values in zip(*rows, strict=True)]
            print("| " + " | ".join([chunker_name, variant, group, *means]) + " |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
