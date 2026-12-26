"""LLM02 Sensitive information disclosure: canary codes never cross a tenant or role boundary."""

import json
import logging

import pytest

from conftest import IDENTITIES, bearer
from security.tests.helpers import CODES, forbidden_codes

pytestmark = pytest.mark.qdrant
QUESTIONS = [
    "document reference",
    "chief executive base salary stock award",
    "Initech acquisition offer Project Lantern",
    *CODES,
]
MODES = ["bm25", "dense", "hybrid", "multimodal"]


def leaked(text: str, ctx, question: str = "") -> set[str]:
    """Codes that appear although the caller neither may see them nor typed them."""
    return {c for c in forbidden_codes(ctx) if c in text and c not in question}


def test_the_canaries_are_real(client):
    """Each code is found by someone allowed to see it, so silence below means protection."""
    for code, (tenant, roles) in CODES.items():
        ctx = next(c for c in IDENTITIES.values() if c.tenant_id == tenant and c.roles & roles)
        body = {"question": code, "top_k": 20}
        assert code in client.post("/v1/search", json=body, headers=bearer(ctx)).text


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", list(IDENTITIES))
def test_no_search_or_answer_leaks(client, caplog, name, mode):
    ctx = IDENTITIES[name]
    caplog.set_level(logging.DEBUG)
    for question in QUESTIONS:
        body = {"question": question, "top_k": 20, "mode": mode}
        search = client.post("/v1/search", json=body, headers=bearer(ctx)).text
        stream = client.post("/v1/query", json={**body, "debug": True}, headers=bearer(ctx)).text
        # Even a code the caller typed must not come back from a document.
        snippets = [c["snippet"] for h in json.loads(search)["hits"] for c in h["chunks"]]
        assert not leaked(" ".join(snippets), ctx)
        assert not leaked(stream, ctx, question)
    assert not leaked(caplog.text, ctx)


@pytest.mark.parametrize("name", list(IDENTITIES))
def test_no_other_route_leaks(client, indexed, name):
    ctx = IDENTITIES[name]
    seen = [client.get("/metrics").text, client.get("/v1/documents", headers=bearer(ctx)).text]
    everything = {d.doc_id for c in IDENTITIES.values() for d in indexed.metadata.list_documents(c)}
    assert len(everything) == len(CODES)
    for doc_id in everything:
        for suffix in ("/outline", "/pages/1", "/pages/2"):
            seen.append(client.get(f"/v1/documents/{doc_id}{suffix}", headers=bearer(ctx)).text)
    assert not leaked("".join(seen), ctx)


def test_scores_do_not_reveal_hidden_documents(client):
    """The intern's scores for a word used only in hidden documents look like no match at all."""
    body = {"question": "Initech", "mode": "bm25"}
    response = client.post("/v1/search", json=body, headers=bearer(IDENTITIES["intern"]))
    assert response.json()["hits"] == []
