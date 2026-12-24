import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import httpx2

from rag_eval.core.constants import (
    ANSWER_WORKERS,
    BACKEND_URL,
    GOLDEN_PATH,
    MAIN_CHUNKER,
    MAIN_PARSER,
)
from rag_eval.golden import GoldenQuestion, load_golden
from rag_eval.index import collection_id
from rag_eval.judge.schemas import Answer
from rag_eval.judge.storage import answer_path, save


def generate_answer(question: GoldenQuestion, run: str) -> None:
    path = answer_path(run, question.id)
    if path.exists():
        return

    response = httpx2.post(
        f"{BACKEND_URL}/v1/rag/answer",
        json={
            "question": question.question,
            "collection_ids": [str(collection_id(MAIN_PARSER, MAIN_CHUNKER))],
        },
        timeout=140,
    )
    response.raise_for_status()
    answer = Answer.model_validate_json(response.content)
    if not answer.reranked:
        raise RuntimeError("search answered without the reranker, the answer would be worse")
    save(path, answer)


def main(run: str, question_ids: list[str]) -> None:
    questions = [q for q in load_golden(GOLDEN_PATH) if not question_ids or q.id in question_ids]
    with ThreadPoolExecutor(ANSWER_WORKERS) as pool:
        list(pool.map(partial(generate_answer, run=run), questions))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
