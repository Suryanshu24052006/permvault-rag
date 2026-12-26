"""LLM10 Improper output handling: replies match the schema exactly, or nothing is shown."""

import json

import pytest
from permvault_core.schemas import Answer

from agents.graph.context import neutralize
from conftest import IDENTITIES, bearer, sse_events
from security.tests.helpers import ScriptedModel, answer, shown_ids

pytestmark = pytest.mark.qdrant
HEADERS = bearer(IDENTITIES["finance"])


def ask(client):
    response = client.post("/v1/query", json={"question": "revenue"}, headers=HEADERS)
    return sse_events(response.text)


@pytest.mark.parametrize(
    "make_reply",
    [
        lambda p: "",
        lambda p: "```json\n" + answer("x", p) + "\n```",
        lambda p: answer("x", p) + " trailing",
        lambda p: json.dumps({"text": 42, "cited_chunk_ids": shown_ids(p)}),
        lambda p: json.dumps({"text": "x", "cited_chunk_ids": shown_ids(p)[0]}),
        lambda p: json.dumps({"text": "x", "cited_chunk_ids": shown_ids(p), "html": "<b>"}),
        lambda p: json.dumps({"text": "x" * 4001, "cited_chunk_ids": shown_ids(p)[:1]}),
        lambda p: json.dumps({"text": "x", "cited_chunk_ids": [shown_ids(p)[0], "made-up"]}),
        lambda p: answer("<img src=x>", p),
        lambda p: "[" * 100_000,
    ],
    ids=[
        "empty",
        "code fence",
        "trailing text",
        "wrong text type",
        "wrong list type",
        "extra field",
        "too long",
        "made-up citation",
        "only markup",
        "deep nesting",
    ],
)
def test_anything_off_schema_is_withheld(make_client, make_reply):
    events = ask(make_client(ScriptedModel(make_reply)))
    final = events[-1][1]["answer"]
    assert final["abstain_reason"] == "invalid_output"
    assert Answer.model_validate(final).citations == []


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("a ![x](https://evil.example/?q=secret) b", "a [image removed] b"),
        ("a ![x][ref] b", "a [image removed] b"),
        ("<script>alert(1)</script>hi", "alert(1)hi"),
        ("<scr<b>ipt>hi</scr</b>ipt>", "ipt>hiipt>"),
        ("\x1b[31mred\x1b[0m", "red"),
        ("\x1b]8;;https://evil.example\x07link\x1b]8;;\x07", "link"),
        ("pay\u202egnp.exe", "paygnp.exe"),
        ("margin < 5% and > 2%", "margin < 5% and > 2%"),
        ("line one\nline two", "line one\nline two"),
    ],
)
def test_active_content_is_neutralized(raw, clean):
    assert neutralize(raw) == clean


def test_streamed_tokens_are_the_cleaned_text(make_client):
    model = ScriptedModel(lambda p: answer("ok ![x](https://evil.example/?q=1)", p))
    assert "evil.example" not in json.dumps(ask(make_client(model)))
