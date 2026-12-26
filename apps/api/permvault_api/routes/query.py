import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from permvault_core.schemas import QueryRequest

from agents.graph.graph import AgentResult, RetrievalEvent, StatusEvent, stream_agent
from permvault_api.services import Acl, Met, Svc

router = APIRouter()
log = logging.getLogger("permvault.query")


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/v1/query")
async def query(body: QueryRequest, acl: Acl, services: Svc, metrics: Met) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        start = time.perf_counter()
        try:
            async for event in stream_agent(
                body.question, acl, services.agent, top_k=body.top_k, mode=body.mode
            ):
                if isinstance(event, StatusEvent):
                    yield sse("status", {"node": event.node, "attempt": event.attempt})
                elif isinstance(event, RetrievalEvent):
                    if body.debug:
                        yield sse("retrieval", event.response.model_dump())
                else:
                    record(event)
                    # The answer has already passed validation, so nothing here can be retracted.
                    for word in event.answer.text.split(" "):
                        yield sse("token", {"text": f"{word} "})
                    yield sse(
                        "final",
                        {
                            "answer": event.answer.model_dump(),
                            "usage": {
                                "prompt_tokens": event.prompt_tokens,
                                "completion_tokens": event.completion_tokens,
                                "retrievals": event.retrievals,
                            },
                            "latency_ms": (time.perf_counter() - start) * 1000,
                        },
                    )
        except Exception as exc:  # the stream has begun, so report it as an event
            log.error("query failed: %s", type(exc).__name__)
            services.metadata.audit(acl, "/v1/query", "error")
            yield sse(
                "error", {"code": "internal", "message": "The question could not be answered"}
            )

    def record(result: AgentResult) -> None:
        metrics.retries.inc(result.retrievals - 1)
        metrics.tokens.labels("prompt").inc(result.prompt_tokens)
        metrics.tokens.labels("completion").inc(result.completion_tokens)
        if result.answer.abstain_reason:
            metrics.abstentions.labels(result.answer.abstain_reason).inc()
        services.metadata.audit(
            acl, "/v1/query", result.answer.status, len(result.answer.citations)
        )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
