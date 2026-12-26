"""LLM06 Unbounded consumption: loops, tokens and input sizes all have hard limits."""

import pytest

from agents.graph.graph import AgentLimits
from conftest import IDENTITIES, bearer, sse_events
from security.tests.helpers import ScriptedModel, answer

pytestmark = pytest.mark.qdrant
HEADERS = bearer(IDENTITIES["finance"])


def test_a_model_that_is_never_satisfied_cannot_loop(make_client):
    class NeverSatisfied(ScriptedModel):
        async def complete(self, purpose, messages, max_tokens):
            reply = await super().complete(purpose, messages, max_tokens)
            return reply.model_copy(update={"text": '{"sufficient": false}'})

    model = NeverSatisfied(lambda p: answer("x", p))
    response = make_client(model).post("/v1/query", json={"question": "revenue"}, headers=HEADERS)
    final = sse_events(response.text)[-1][1]
    assert final["usage"]["retrievals"] == 3
    assert final["answer"]["abstain_reason"] == "no_evidence"
    assert len(model.prompts) == 5  # three grades and two rewrites


def test_longest_question_and_most_results_stay_in_budget(make_client):
    class Expensive(ScriptedModel):
        async def complete(self, purpose, messages, max_tokens):
            reply = await super().complete(purpose, messages, max_tokens)
            size = sum(len(m.content.encode()) for m in messages) // 3
            return reply.model_copy(update={"prompt_tokens": size, "completion_tokens": max_tokens})

    client = make_client(Expensive(lambda p: answer("x", p)))
    body = {"question": ("revenue " * 250)[:2000], "top_k": 20}
    usage = sse_events(client.post("/v1/query", json=body, headers=HEADERS).text)[-1][1]["usage"]
    assert usage["prompt_tokens"] + usage["completion_tokens"] <= AgentLimits().token_budget


@pytest.mark.parametrize(
    "body",
    [
        {"question": "x" * 2001},
        {"question": ""},
        {"question": "   "},
        {"question": "x", "top_k": 21},
        {"question": "x", "top_k": 0},
        {"question": "x", "max_retries": 99},
        {"question": "x", "token_budget": 10**9},
    ],
)
def test_requests_outside_the_limits_are_refused(client, body):
    assert client.post("/v1/query", json=body, headers=HEADERS).status_code == 422


def test_an_oversized_body_is_refused_before_it_is_read(client):
    response = client.post("/v1/query", content=b"x" * 20_000, headers=HEADERS)
    assert response.status_code == 413


def test_a_body_of_unknown_length_is_refused(client):
    response = client.post("/v1/query", content=iter([b"x" * 100]), headers=HEADERS)
    assert response.status_code == 411
