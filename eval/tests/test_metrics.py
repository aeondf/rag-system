from uuid import uuid4

from rag_eval.metrics import Hit, score


def test_scores_for_one_of_two_evidences_found_second() -> None:
    hits = [Hit(uuid4(), "x" * 3000), Hit(uuid4(), "x" * 3000)]

    scores = score([2, None], hits)

    assert (scores.recall_5, scores.mrr_10) == (0.5, 0.5)
    # Второй чанк уже не помещается в 5000 символов.
    assert scores.recall_context == 0.0


def test_perfect_answer_scores_one() -> None:
    scores = score([1, 1], [Hit(uuid4(), "x")])

    assert (scores.recall_5, scores.recall_context, scores.ndcg_10) == (1.0, 1.0, 1.0)
