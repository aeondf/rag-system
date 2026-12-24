from fastapi import APIRouter

from backend.api.deps import LLMGatewayDep, SearchDep, SettingsDep
from backend.core.constants import RAG_TOP_K
from backend.rag.citations import cited_numbers
from backend.rag.prompt import SYSTEM_PROMPT, build_prompt
from backend.schemas.v1.rag import Citation, RagAnswerRequest, RagAnswerResponse, Usage

router = APIRouter(tags=["rag"])


@router.post("/rag/answer")
async def rag_answer(
    body: RagAnswerRequest, settings: SettingsDep, search: SearchDep, llm: LLMGatewayDep
) -> RagAnswerResponse:
    found = await search.search(body.question, body.collection_ids, RAG_TOP_K)
    chunks = found.results
    prompt = build_prompt(body.question, chunks)
    result = await llm.generate(settings.answer_model, SYSTEM_PROMPT, prompt)

    citations = []
    for number in cited_numbers(result.text, len(chunks)):
        chunk = chunks[number - 1]
        citations.append(
            Citation(
                number=number,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                page=chunk.page,
                text=chunk.text,
            )
        )

    return RagAnswerResponse(
        answer=result.text,
        citations=citations,
        reranked=found.reranked,
        usage=Usage(
            input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens
        ),
    )
