"""Specification: the agent stops after two retries, stays in budget, and abstains safely."""

import asyncio
import json

import pytest
from agents.graph.graph import AgentDeps, AgentLimits, run_agent
from agents.graph.llm import LlmReply
from permvault_core.acl import AclContext
from permvault_core.schemas import BBox, Citation, SearchHit, SearchResponse, StageScores

CTX = AclContext(tenant_id="acme", user_id="user_finance", roles=frozenset({"finance"}))
SCORES = StageScores(
    bm25=1.0,
    dense=None,
    visual=None,
    bm25_rank=1,
    dense_rank=None,
    visual_rank=None,
    rrf=1 / 61,
    rerank=2.0,
)


def hit(chunk_id: str = "c1") -> SearchHit:
    citation = Citation(
        chunk_id=chunk_id,
        doc_id="d1",
        title="Q3 report",
        page=1,
        kind="text",
        bbox=BBox(x0=0.1, y0=0.1, x1=0.9, y1=0.2),
        snippet="Revenue was 42 million.",
    )
    return SearchHit(doc_id="d1", title="Q3 report", page=1, chunks=[citation], scores=SCORES)


class Retriever:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.calls: list[tuple[AclContext, str]] = []

    def __call__(self, ctx: AclContext, question: str, top_k: int, mode: str) -> SearchResponse:
        self.calls.append((ctx, question))
        return SearchResponse(hits=self.hits, stages=[])


class ScriptedLlm:
    """Replies per purpose. Each reply claims to cost its full allowance unless told otherwise."""

    def __init__(self, *, sufficient: bool = True, answer: str | None = None) -> None:
        self.sufficient = sufficient
        self.answer = answer or json.dumps({"text": "42 million.", "cited_chunk_ids": ["c1"]})
        self.purposes: list[str] = []
        self.spent = 0

    async def complete(self, purpose, messages, max_tokens) -> LlmReply:
        self.purposes.append(purpose)
        text = {
            "grade": json.dumps({"sufficient": self.sufficient}),
            "rewrite": f"rewritten question {len(self.purposes)}",
            "generate": self.answer,
        }[purpose]
        prompt_tokens = sum(len(m.content.encode()) for m in messages) // 4
        self.spent += prompt_tokens + max_tokens
        return LlmReply(text=text, prompt_tokens=prompt_tokens, completion_tokens=max_tokens)


def run(retriever, llm, limits=None):
    deps = AgentDeps(retrieve=retriever, llm=llm)
    return asyncio.run(run_agent("What was revenue?", CTX, deps, limits=limits or AgentLimits()))


def test_default_limits():
    assert AgentLimits().max_retries == 2
    assert AgentLimits().token_budget == 8000


def test_answers_with_citations_from_the_evidence():
    result = run(Retriever([hit()]), ScriptedLlm())
    assert result.answer.status == "answered"
    assert result.answer.text == "42 million."
    assert [c.chunk_id for c in result.answer.citations] == ["c1"]
    assert result.retrievals == 1


def test_stops_after_two_retries_when_evidence_is_never_enough():
    retriever, llm = Retriever([hit()]), ScriptedLlm(sufficient=False)
    result = run(retriever, llm)
    assert len(retriever.calls) == 3
    assert result.retrievals == 3
    assert llm.purposes.count("rewrite") == 2
    assert "generate" not in llm.purposes
    assert result.answer.status == "abstained"
    assert result.answer.abstain_reason == "no_evidence"
    assert result.answer.citations == []


def test_stops_after_two_retries_when_nothing_is_found():
    retriever = Retriever([])
    result = run(retriever, ScriptedLlm())
    assert len(retriever.calls) == 3
    assert result.answer.abstain_reason == "no_evidence"


def test_max_retries_cannot_be_raised_above_two():
    with pytest.raises(ValueError):
        AgentLimits(max_retries=3)


@pytest.mark.parametrize("budget", [1, 200, 700, 1500, 3000])
def test_token_budget_is_never_exceeded(budget):
    llm = ScriptedLlm(sufficient=False)
    result = run(Retriever([hit()]), llm, AgentLimits(token_budget=budget))
    assert llm.spent <= budget
    assert result.tokens_used <= budget
    assert result.answer.status == "abstained"


def test_spent_budget_is_reported_as_the_reason():
    llm = ScriptedLlm()
    result = run(Retriever([hit()]), llm, AgentLimits(token_budget=1))
    assert llm.purposes == []
    assert result.answer.abstain_reason == "budget_exhausted"


@pytest.mark.parametrize(
    "bad_answer",
    [
        "not json",
        "[]",
        json.dumps({"text": "42", "cited_chunk_ids": ["someone-elses-chunk"]}),
        json.dumps({"text": "42", "cited_chunk_ids": []}),
        json.dumps({"text": "", "cited_chunk_ids": ["c1"]}),
        json.dumps({"text": "42"}),
        json.dumps({"text": "42", "cited_chunk_ids": ["c1"], "tool": "delete_document"}),
    ],
)
def test_invalid_output_abstains_and_reveals_nothing(bad_answer):
    result = run(Retriever([hit()]), ScriptedLlm(answer=bad_answer))
    assert result.answer.status == "abstained"
    assert result.answer.abstain_reason == "invalid_output"
    assert result.answer.citations == []
    assert "someone-elses-chunk" not in result.answer.model_dump_json()


def test_every_retry_keeps_the_same_access_context():
    retriever = Retriever([hit()])
    run(retriever, ScriptedLlm(sufficient=False))
    assert all(ctx is CTX for ctx, _ in retriever.calls)


def test_abstention_is_deterministic():
    results = [run(Retriever([]), ScriptedLlm()).answer for _ in range(2)]
    assert results[0] == results[1]
