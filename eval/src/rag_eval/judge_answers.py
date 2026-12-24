import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from rag_eval.core.constants import GOLDEN_PATH, JUDGE_WORKERS
from rag_eval.golden import GoldenQuestion, load_golden
from rag_eval.judge.client import ask_judge
from rag_eval.judge.prompts import (
    CORRECTNESS_SYSTEM,
    FAITHFULNESS_SYSTEM,
    correctness_prompt,
    faithfulness_prompt,
)
from rag_eval.judge.reference import reference_text
from rag_eval.judge.report import print_problems, print_summary
from rag_eval.judge.schemas import Answer, Correctness, Faithfulness, Verdicts
from rag_eval.judge.storage import answer_path, save, verdicts_path


def judge_answer(question: GoldenQuestion, run: str) -> Verdicts:
    path = verdicts_path(run, question.id)
    if path.exists():
        return Verdicts.model_validate_json(path.read_bytes())

    answer = Answer.model_validate_json(answer_path(run, question.id).read_bytes())
    references = [reference_text(item) for item in question.evidence]
    verdicts = Verdicts(
        correctness=ask_judge(
            Correctness, CORRECTNESS_SYSTEM, correctness_prompt(question, references, answer)
        ),
        faithfulness=ask_judge(
            Faithfulness, FAITHFULNESS_SYSTEM, faithfulness_prompt(question, answer)
        ),
    )
    save(path, verdicts)
    return verdicts


def main(run: str) -> None:
    questions = [q for q in load_golden(GOLDEN_PATH) if answer_path(run, q.id).exists()]
    with ThreadPoolExecutor(JUDGE_WORKERS) as pool:
        verdicts = pool.map(partial(judge_answer, run=run), questions)
        results = {q.id: item for q, item in zip(questions, verdicts, strict=True)}

    print_summary(results, questions)
    print_problems(results)


if __name__ == "__main__":
    main(sys.argv[1])
