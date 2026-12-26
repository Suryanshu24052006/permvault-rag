"""A real MCP client talks to the server, which calls the real API."""

import asyncio
import json

import httpx
import pytest
from mcp import Client
from permvault_mcp.server import ApiClient, build_server

from conftest import IDENTITIES, bearer

pytestmark = pytest.mark.qdrant


def call(client, token, tool, arguments):
    async def scenario():
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as http:
            server = build_server(ApiClient("http://api", http), stdio_token=token)
            async with Client(server) as mcp:
                return await mcp.call_tool(tool, arguments)

    return asyncio.run(scenario())


def token_for(name):
    return bearer(IDENTITIES[name])["Authorization"].removeprefix("Bearer ")


def test_query_returns_tagged_text(client):
    result = call(client, token_for("finance"), "query_documents", {"question": "operating margin"})
    assert not result.is_error
    text = json.dumps([c.model_dump(mode="json") for c in result.content])
    assert "11.6%" in text
    assert "untrusted_text" in text


def test_query_respects_the_callers_role(client):
    question = {"question": "chief executive base salary", "top_k": 20}
    result = call(client, token_for("intern"), "query_documents", question)
    assert not result.is_error
    assert "640,000" not in str(result)


def test_outline(client, indexed):
    doc = indexed.metadata.list_documents(IDENTITIES["finance"])[0]
    result = call(client, token_for("finance"), "get_document_outline", {"doc_id": doc.doc_id})
    assert not result.is_error
    assert doc.title in str(result)


@pytest.mark.parametrize("token", ["", "nonsense"])
def test_without_a_valid_token_nothing_is_returned(client, token):
    result = call(client, token, "query_documents", {"question": "revenue"})
    assert result.is_error
    assert "token" in str(result.content)


@pytest.mark.parametrize("doc_id", ["../evals/results", "x/pages/1", "%2e%2e", ""])
def test_a_document_id_cannot_reach_another_route(client, doc_id):
    result = call(client, token_for("finance"), "get_document_outline", {"doc_id": doc_id})
    assert result.is_error


def test_over_http_the_servers_own_token_is_never_used(monkeypatch):
    from types import SimpleNamespace

    from permvault_mcp.server import caller_token

    monkeypatch.setenv("PERMVAULT_TOKEN", "server-token")
    assert caller_token(SimpleNamespace(headers=None), None) == ""
    assert caller_token(SimpleNamespace(headers={}), None) == ""
    assert caller_token(SimpleNamespace(headers={"Authorization": "Bearer t"}), None) == "t"
