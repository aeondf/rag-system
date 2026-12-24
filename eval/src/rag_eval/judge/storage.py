from pathlib import Path

from pydantic import BaseModel

from rag_eval.core.constants import ANSWERS_DIR, VERDICTS_DIR


def answer_path(run: str, question_id: str) -> Path:
    return ANSWERS_DIR / run / f"{question_id}.json"


def verdicts_path(run: str, question_id: str) -> Path:
    return VERDICTS_DIR / run / f"{question_id}.json"


def save(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2))
