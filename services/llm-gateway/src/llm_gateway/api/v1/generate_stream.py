from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from llm_gateway.api.deps import SettingsDep, resolve_provider
from llm_gateway.api.sse import events_to_sse, next_event
from llm_gateway.schemas.v1.generate import GenerateRequest

router = APIRouter(tags=["generate"])


@router.post(
    "/generate/stream",
    response_class=StreamingResponse,
    description="Server-Sent Events: many `delta`, then one `done` or `error`.",
)
async def generate_stream(
    body: GenerateRequest, request: Request, settings: SettingsDep
) -> StreamingResponse:
    provider, model = resolve_provider(request, body.model)
    system = settings.default_system_prompt if body.system is None else body.system
    timeout_s = settings.stream_silence_timeout_s

    events = provider.generate_stream(model, system, body.prompt)
    # Первое событие ждём до отправки кода 200: сбой здесь ещё станет обычным 502 или 504.
    first = await next_event(events, timeout_s)

    return StreamingResponse(
        events_to_sse(first, events, timeout_s), media_type="text/event-stream"
    )
