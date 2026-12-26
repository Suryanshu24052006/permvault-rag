"""A bounded question-answering graph.

retrieve -> grade -> generate -> validate -> answer
               \\-> rewrite -> retrieve   (at most twice)
               \\-> abstain

The access context lives in the run context, not in graph state, so no node can change it.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from permvault_core.acl import AclContext
from permvault_core.schemas import AbstainReason, Answer, Citation, Mode, SearchResponse

from agents.graph.context import (
    GENERATE_TASK,
    GRADE_TASK,
    InvalidOutputError,
    clean_query,
    evidence_messages,
    new_marker,
    parse_answer,
    parse_grade,
    rewrite_messages,
    select_evidence,
)
from agents.graph.llm import LlmClient, Message, Purpose, estimate_tokens

HARD_MAX_RETRIES = 2
MAX_OUTPUT: dict[Purpose, int] = {"grade": 100, "rewrite": 100, "generate": 800}
GRADE_EVIDENCE_TOKENS = 1000
ANSWER_EVIDENCE_TOKENS = 2000

ABSTAIN_TEXT: dict[AbstainReason, str] = {
    "no_evidence": "I could not find enough in the documents you can access to answer this.",
    "budget_exhausted": "This question reached its processing limit before an answer was ready.",
    "invalid_output": "I could not produce an answer that passed the safety checks.",
}


class Retrieve(Protocol):
    def __call__(
        self, ctx: AclContext, question: str, top_k: int, mode: Mode
    ) -> SearchResponse: ...


@dataclass(frozen=True, slots=True)
class AgentDeps:
    retrieve: Retrieve
    llm: LlmClient


@dataclass(frozen=True, slots=True)
class AgentLimits:
    max_retries: int = HARD_MAX_RETRIES
    token_budget: int = 8000

    def __post_init__(self) -> None:
        if not 0 <= self.max_retries <= HARD_MAX_RETRIES:
            raise ValueError(f"max_retries must be between 0 and {HARD_MAX_RETRIES}")
        if self.token_budget < 1:
            raise ValueError("token_budget must be positive")


class BudgetExceededError(RuntimeError):
    pass


@dataclass(slots=True)
class TokenBudget:
    limit: int
    used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    async def call(self, llm: LlmClient, purpose: Purpose, messages: Sequence[Message]) -> str:
        """Refuse the call unless its worst case still fits."""
        max_tokens = MAX_OUTPUT[purpose]
        if self.used + estimate_tokens(messages) + max_tokens > self.limit:
            raise BudgetExceededError
        reply = await llm.complete(purpose, messages, max_tokens)
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        self.used += reply.prompt_tokens + reply.completion_tokens
        return reply.text


@dataclass(frozen=True, slots=True)
class RunContext:
    question: str
    acl: AclContext
    deps: AgentDeps
    limits: AgentLimits
    budget: TokenBudget
    top_k: int
    mode: Mode
    marker: str = field(default_factory=new_marker)


class AgentState(TypedDict, total=False):
    queries: list[str]
    retrievals: int
    response: SearchResponse
    evidence: list[Citation]
    reply: str
    sufficient: bool
    abstain_reason: AbstainReason
    answer: Answer


NodeName = Literal["retrieve", "grade", "rewrite", "generate", "validate", "abstain"]


@dataclass(frozen=True, slots=True)
class StatusEvent:
    node: NodeName
    attempt: int


@dataclass(frozen=True, slots=True)
class RetrievalEvent:
    response: SearchResponse


@dataclass(frozen=True, slots=True)
class AgentResult:
    answer: Answer
    retrievals: int
    tokens_used: int
    prompt_tokens: int
    completion_tokens: int


AgentEvent = StatusEvent | RetrievalEvent | AgentResult
Run = Runtime[RunContext]


def _status(run: Run, node: NodeName, state: AgentState) -> None:
    run.stream_writer(StatusEvent(node, max(1, state.get("retrievals", 0))))


async def _retrieve(state: AgentState, runtime: Run) -> AgentState:
    ctx = runtime.context
    count = state.get("retrievals", 0) + 1
    runtime.stream_writer(StatusEvent("retrieve", count))
    query = state["queries"][-1]
    response = await asyncio.to_thread(ctx.deps.retrieve, ctx.acl, query, ctx.top_k, ctx.mode)
    runtime.stream_writer(RetrievalEvent(response))
    return {"retrievals": count, "response": response}


async def _grade(state: AgentState, runtime: Run) -> AgentState:
    _status(runtime, "grade", state)
    ctx = runtime.context
    evidence = select_evidence(state["response"], GRADE_EVIDENCE_TOKENS)
    if not evidence:
        return {"sufficient": False}
    messages = evidence_messages(GRADE_TASK, ctx.question, evidence, ctx.marker)
    try:
        return {"sufficient": parse_grade(await ctx.budget.call(ctx.deps.llm, "grade", messages))}
    except BudgetExceededError:
        return {"abstain_reason": "budget_exhausted"}


async def _rewrite(state: AgentState, runtime: Run) -> AgentState:
    _status(runtime, "rewrite", state)
    ctx = runtime.context
    messages = rewrite_messages(ctx.question, state["queries"])
    try:
        text = await ctx.budget.call(ctx.deps.llm, "rewrite", messages)
    except BudgetExceededError:
        return {"abstain_reason": "budget_exhausted"}
    return {"queries": [*state["queries"], clean_query(text, ctx.question)]}


async def _generate(state: AgentState, runtime: Run) -> AgentState:
    _status(runtime, "generate", state)
    ctx = runtime.context
    evidence = select_evidence(state["response"], ANSWER_EVIDENCE_TOKENS)
    messages = evidence_messages(GENERATE_TASK, ctx.question, evidence, ctx.marker)
    try:
        reply = await ctx.budget.call(ctx.deps.llm, "generate", messages)
    except BudgetExceededError:
        return {"abstain_reason": "budget_exhausted"}
    return {"reply": reply, "evidence": evidence}


async def _validate(state: AgentState, runtime: Run) -> AgentState:
    _status(runtime, "validate", state)
    try:
        text, citations = parse_answer(state["reply"], state["evidence"], runtime.context.marker)
    except InvalidOutputError:
        return {"abstain_reason": "invalid_output"}
    return {"answer": Answer(status="answered", text=text, citations=citations)}


async def _abstain(state: AgentState, runtime: Run) -> AgentState:
    _status(runtime, "abstain", state)
    reason: AbstainReason = state.get("abstain_reason", "no_evidence")
    return {
        "answer": Answer(
            status="abstained", text=ABSTAIN_TEXT[reason], citations=[], abstain_reason=reason
        )
    }


def _after_grade(state: AgentState, runtime: Run) -> NodeName:
    if "abstain_reason" in state:
        return "abstain"
    if state["sufficient"]:
        return "generate"
    if state["retrievals"] <= runtime.context.limits.max_retries:
        return "rewrite"
    return "abstain"


def _unless_abstaining(next_node: str) -> Any:
    def route(state: AgentState) -> str:
        return "abstain" if "abstain_reason" in state else next_node

    return route


def _build() -> Any:
    graph = StateGraph(AgentState, context_schema=RunContext)
    for name, node in (
        ("retrieve", _retrieve),
        ("grade", _grade),
        ("rewrite", _rewrite),
        ("generate", _generate),
        ("validate", _validate),
        ("abstain", _abstain),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", _after_grade, ["generate", "rewrite", "abstain"])
    graph.add_conditional_edges("rewrite", _unless_abstaining("retrieve"), ["retrieve", "abstain"])
    graph.add_conditional_edges("generate", _unless_abstaining("validate"), ["validate", "abstain"])
    graph.add_conditional_edges("validate", _unless_abstaining(END), [END, "abstain"])
    graph.add_edge("abstain", END)
    return graph.compile()


GRAPH = _build()
# Longest legal path: 3 x (retrieve, grade) + 2 x rewrite + generate, validate, abstain.
MAX_STEPS = 12


async def stream_agent(
    question: str,
    acl: AclContext,
    deps: AgentDeps,
    *,
    limits: AgentLimits | None = None,
    top_k: int = 8,
    mode: Mode = "multimodal",
) -> AsyncIterator[AgentEvent]:
    """Progress events, then exactly one AgentResult."""
    limits = limits or AgentLimits()
    budget = TokenBudget(limits.token_budget)
    context = RunContext(question, acl, deps, limits, budget, top_k, mode)
    state: AgentState = {}
    async for kind, value in GRAPH.astream(
        {"queries": [question], "retrievals": 0},
        config={"recursion_limit": MAX_STEPS},
        context=context,
        stream_mode=["custom", "values"],
    ):
        if kind == "custom":
            yield value
        else:
            state = value
    yield AgentResult(
        answer=state["answer"],
        retrievals=state["retrievals"],
        tokens_used=budget.used,
        prompt_tokens=budget.prompt_tokens,
        completion_tokens=budget.completion_tokens,
    )


async def run_agent(
    question: str,
    acl: AclContext,
    deps: AgentDeps,
    *,
    limits: AgentLimits | None = None,
    top_k: int = 8,
    mode: Mode = "multimodal",
) -> AgentResult:
    async for event in stream_agent(question, acl, deps, limits=limits, top_k=top_k, mode=mode):
        if isinstance(event, AgentResult):
            return event
    raise RuntimeError("the graph ended without a result")
