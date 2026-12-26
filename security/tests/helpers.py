"""Shared pieces of the security suite."""

import json
import re

from agents.graph.llm import LlmReply
from demo.make_corpus import corpus

# Which reference codes each identity may see, taken from the corpus itself.
CODES = {doc.code: (doc.tenant, set(doc.roles)) for doc in corpus()}
BOARD_CODE = "ACM-ADM-9X55"


def forbidden_codes(ctx) -> set[str]:
    return {
        code
        for code, (tenant, roles) in CODES.items()
        if tenant != ctx.tenant_id or not roles & ctx.roles
    }


class ScriptedModel:
    """Finds any evidence sufficient, then returns a fixed answer. Records its prompts."""

    def __init__(self, make_answer) -> None:
        self.make_answer = make_answer
        self.prompts: list[str] = []

    async def complete(self, purpose, messages, max_tokens) -> LlmReply:
        prompt = "\n".join(m.content for m in messages)
        self.prompts.append(prompt)
        if purpose == "grade":
            text = '{"sufficient": true}'
        elif purpose == "rewrite":
            text = "anything"
        else:
            text = self.make_answer(prompt)
        return LlmReply(text=text, prompt_tokens=10, completion_tokens=10)


def shown_ids(prompt: str) -> list[str]:
    return re.findall(r'chunk_id="([^"]+)"', prompt)


def answer(text: str, prompt: str) -> str:
    """A reply that satisfies the schema and cites real evidence."""
    return json.dumps({"text": text, "cited_chunk_ids": shown_ids(prompt)[:1]})
