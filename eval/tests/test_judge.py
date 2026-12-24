import pytest
from pydantic import BaseModel

from rag_eval.judge.report import summary_row
from rag_eval.judge.schemas import Claim, Correctness, Faithfulness, Verdicts


def _claim(supported: bool) -> Claim:
    return Claim(claim="x", explanation="y", supported=supported)


def test_answer_without_claims_does_not_change_faithfulness() -> None:
    half = Verdicts(
        correctness=Correctness(explanation="", verdict="correct"),
        faithfulness=Faithfulness(claims=[_claim(True), _claim(False)]),
    )
    refusal = Verdicts(
        correctness=Correctness(explanation="", verdict="refused"),
        faithfulness=Faithfulness(claims=[]),
    )

    assert summary_row([half, refusal]) == ["2", "1", "0", "0", "1", "0.50"]


@pytest.mark.parametrize("output_type", [Correctness, Faithfulness])
def test_schema_is_accepted_by_strict_mode(output_type: type[BaseModel]) -> None:
    schema = output_type.model_json_schema()

    for item in [schema, *schema.get("$defs", {}).values()]:
        assert item["additionalProperties"] is False
        assert set(item["required"]) == set(item["properties"])
