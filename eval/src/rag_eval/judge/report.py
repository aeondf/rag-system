from collections import Counter
from statistics import mean

from rag_eval.golden import GoldenQuestion
from rag_eval.judge.schemas import Verdicts

VERDICTS = ["correct", "partial", "wrong", "refused"]


def summary_row(verdicts: list[Verdicts]) -> list[str]:
    counts: Counter[str] = Counter(item.correctness.verdict for item in verdicts)
    scores = [item.faithfulness.score for item in verdicts if item.faithfulness.score is not None]
    faithfulness = f"{mean(scores):.2f}" if scores else "-"
    return [str(len(verdicts)), *(str(counts[name]) for name in VERDICTS), faithfulness]


def print_summary(results: dict[str, Verdicts], questions: list[GoldenQuestion]) -> None:
    groups = {
        "all": questions,
        "ru": [q for q in questions if q.language == "ru"],
        "en": [q for q in questions if q.language == "en"],
    }
    columns = ["group", "questions", *VERDICTS, "faithfulness"]
    print("| " + " | ".join(columns) + " |")
    print("|---" * len(columns) + "|")
    for name, members in groups.items():
        print("| " + " | ".join([name, *summary_row([results[q.id] for q in members])]) + " |")


def print_problems(results: dict[str, Verdicts]) -> None:
    for question_id, item in results.items():
        if item.correctness.verdict != "correct":
            print(f"\n{question_id}: {item.correctness.verdict}. {item.correctness.explanation}")
        for claim in item.faithfulness.claims:
            if not claim.supported:
                print(f"\n{question_id}: нет в источниках: {claim.claim}\n  {claim.explanation}")
