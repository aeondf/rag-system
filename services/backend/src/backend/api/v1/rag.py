from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from backend.api.deps import LLMGatewayDep, SearchDep, SettingsDep
from backend.core.constants import RAG_TOP_K
from backend.rag.citations import build_citations
from backend.rag.prompt import SYSTEM_PROMPT, build_prompt
from backend.rag.stream import answer_to_sse
from backend.schemas.v1.rag import RagAnswerRequest, RagAnswerResponse, Usage

router = APIRouter(tags=["rag"])


@router.post("/rag/answer")
async def rag_answer(
    body: RagAnswerRequest, settings: SettingsDep, search: SearchDep, llm: LLMGatewayDep
) -> RagAnswerResponse:
    found = await search.search(body.question, body.collection_ids, RAG_TOP_K)
    prompt = build_prompt(body.question, found.results)
    result = await llm.generate(settings.answer_model, SYSTEM_PROMPT, prompt)

    return RagAnswerResponse(
        answer=result.text,
        citations=build_citations(result.text, found.results),
        reranked=found.reranked,
        usage=Usage(
            input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens
        ),
    )


@router.post(
    "/rag/answer/stream",
    response_class=StreamingResponse,
    description="Server-Sent Events: many `delta`, then one `done` with citations or `error`.",
)
async def rag_answer_stream(
    body: RagAnswerRequest, settings: SettingsDep, search: SearchDep, llm: LLMGatewayDep
) -> StreamingResponse:
    found = await search.search(body.question, body.collection_ids, RAG_TOP_K)
    prompt = build_prompt(body.question, found.results)

    events = llm.generate_stream(settings.answer_model, SYSTEM_PROMPT, prompt)
    # Первое событие ждём до отправки кода 200: сбой здесь ещё станет обычным 502.
    first = await anext(events)

    return StreamingResponse(answer_to_sse(first, events, found), media_type="text/event-stream")
