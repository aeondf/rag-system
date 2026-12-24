import httpx2
from pydantic import BaseModel

from rag_eval.core.constants import JUDGE_MODEL, LLM_GATEWAY_URL


def ask_judge[Output: BaseModel](output_type: type[Output], system: str, prompt: str) -> Output:
    response = httpx2.post(
        f"{LLM_GATEWAY_URL}/v1/generate",
        json={
            "model": JUDGE_MODEL,
            "system": system,
            "prompt": prompt,
            "json_schema": output_type.model_json_schema(),
        },
        timeout=65,
    )
    response.raise_for_status()
    return output_type.model_validate_json(response.json()["text"])
