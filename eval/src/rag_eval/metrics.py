from dataclasses import dataclass
from math import log2
from uuid import UUID

from rag_eval.core.constants import CONTEXT_CHARS
from rag_eval.corpus import CorpusDocument
from rag_eval.golden import Evidence


@dataclass(frozen=True)
class Hit:
    document_id: UUID
    text: str


@dataclass(frozen=True)
class Scores:
    recall_5: float
    recall_10: float
    recall_50: float
    recall_context: float
    mrr_10: float
    ndcg_10: float


def find_rank(evidence: Evidence, document: CorpusDocument, hits: list[Hit]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit.document_id == document.document_id and evidence.is_in(hit.text):
            return rank
    return None


def score(ranks: list[int | None], hits: list[Hit]) -> Scores:
    found = [rank for rank in ranks if rank is not None]

    def recall(k: int) -> float:
        return sum(rank <= k for rank in found) / len(ranks)

    top_10 = [rank for rank in found if rank <= 10]
    ideal = sum(1 / log2(position + 1) for position in range(1, len(ranks) + 1))
    return Scores(
        recall_5=recall(5),
        recall_10=recall(10),
        recall_50=recall(50),
        recall_context=recall(_hits_in_context(hits)),
        mrr_10=1 / min(top_10) if top_10 else 0.0,
        ndcg_10=min(sum(1 / log2(rank + 1) for rank in top_10) / ideal, 1.0),
    )


def _hits_in_context(hits: list[Hit]) -> int:
    # Чанкеры дают куски разной длины, поэтому сравниваем и при равном объёме текста для LLM.
    total = 0
    for count, hit in enumerate(hits):
        total += len(hit.text)
        if total > CONTEXT_CHARS:
            return count
    return len(hits)
