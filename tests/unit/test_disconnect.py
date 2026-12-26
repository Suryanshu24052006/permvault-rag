"""A client that goes away must stop the work, not just the stream."""

import asyncio

from permvault_core.acl import AclContext
from permvault_core.schemas import SearchResponse

from agents.graph.graph import AgentDeps, StatusEvent, stream_agent

CTX = AclContext(tenant_id="acme", user_id="u", roles=frozenset({"finance"}))


def test_cancelling_the_stream_cancels_the_model_call():
    started, cancelled = asyncio.Event(), asyncio.Event()

    class SlowLlm:
        async def complete(self, purpose, messages, max_tokens):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

    async def scenario():
        deps = AgentDeps(lambda *_: SearchResponse(hits=[], stages=[]), SlowLlm())

        async def consume():
            async for event in stream_agent("q", CTX, deps):
                assert isinstance(event, StatusEvent) or event

        task = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.wait_for(cancelled.wait(), 5)

    asyncio.run(scenario())
