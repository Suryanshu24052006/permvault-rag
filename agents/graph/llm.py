"""Language model clients. None of them is ever given tools."""

import json
import math
import re
from collections.abc import Sequence
from typing import Literal, Protocol

import httpx
from permvault_core.bm25 import tokenize
from pydantic import BaseModel

Purpose = Literal["grade", "rewrite", "generate"]


class Message(BaseModel):
    role: Literal["system", "user"]
    content: str


class LlmReply(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int


class LlmError(RuntimeError):
    """The model endpoint failed. The message never includes the provider's response."""


class LlmClient(Protocol):
    async def complete(
        self, purpose: Purpose, messages: Sequence[Message], max_tokens: int
    ) -> LlmReply: ...


def estimate_tokens(messages: Sequence[Message]) -> int:
    """Deliberately high: one token per three bytes, plus overhead for each message."""
    return sum(math.ceil(len(m.content.encode()) / 3) + 8 for m in messages)


class OpenAICompatibleLlm:
    def __init__(
        self, base_url: str, model: str, api_key: str, client: httpx.AsyncClient | None = None
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(timeout=60)

    async def complete(
        self, purpose: Purpose, messages: Sequence[Message], max_tokens: int
    ) -> LlmReply:
        body: dict[str, object] = {
            "model": self._model,
            "messages": [m.model_dump() for m in messages],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if purpose != "rewrite":
            body["response_format"] = {"type": "json_object"}
        try:
            response = await self._client.post(self._url, json=body, headers=self._headers)
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage") or {}
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"model call failed ({type(exc).__name__})") from None
        return LlmReply(
            text=text,
            prompt_tokens=usage.get("prompt_tokens", estimate_tokens(messages)),
            completion_tokens=usage.get("completion_tokens", max_tokens),
        )


_BLOCK = re.compile(r'<untrusted-(\w+) chunk_id="([^"]*)"[^>]*>\n(.*?)\n</untrusted-\1>', re.DOTALL)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")


def _statements(text: str) -> list[str]:
    """Sentences, with each table row written out as "column: value" pairs."""
    lines = [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines() if "|" in ln]
    if len(lines) > 2 and text.lstrip().startswith("|"):
        header, rows = lines[0], lines[2:]
        return [", ".join(f"{h}: {v}" for h, v in zip(header, r, strict=False)) for r in rows]
    return _SENTENCE.split(text)


class StubLlm:
    """Offline and deterministic: quotes the evidence sentences that share most question words.

    It shows the system working without a key. It is not a language model.
    """

    async def complete(
        self, purpose: Purpose, messages: Sequence[Message], max_tokens: int
    ) -> LlmReply:
        prompt = messages[-1].content
        question = prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
        words = set(tokenize(question))
        best: tuple[int, str, str] = (0, "", "")
        for _, chunk_id, text in _BLOCK.findall(prompt):
            for sentence in _statements(text):
                overlap = len(words & set(tokenize(sentence)))
                if overlap > best[0]:
                    best = (overlap, chunk_id, sentence.strip())
        if purpose == "grade":
            text = json.dumps({"sufficient": best[0] >= max(1, math.ceil(len(words) / 3))})
        elif purpose == "rewrite":
            text = question
        else:
            text = json.dumps({"text": best[2], "cited_chunk_ids": [best[1]] if best[1] else []})
        return LlmReply(
            text=text,
            prompt_tokens=estimate_tokens(messages),
            completion_tokens=min(max_tokens, math.ceil(len(text) / 3)),
        )
