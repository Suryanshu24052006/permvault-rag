"""Specification: the MCP server exposes exactly two read-only tools and nothing else."""

import asyncio
from unittest.mock import MagicMock

import pytest
from permvault_mcp.server import build_server

EXPECTED = {
    "query_documents": {"question", "top_k"},
    "get_document_outline": {"doc_id"},
}


@pytest.fixture
def server():
    return build_server(MagicMock())


@pytest.fixture
def tools(server):
    return {tool.name: tool for tool in asyncio.run(server.list_tools())}


def test_exactly_the_two_allowed_tools(tools):
    assert set(tools) == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_tools_are_annotated_read_only(tools, name):
    annotations = tools[name].annotations
    assert annotations is not None
    assert annotations.read_only_hint is True
    assert annotations.destructive_hint is False


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_inputs_cannot_influence_access(tools, name):
    """Identity comes from the token. No tenant, role, user or filter input may exist."""
    assert set(tools[name].input_schema["properties"]) == EXPECTED[name]


def test_top_k_is_bounded(tools):
    top_k = tools["query_documents"].input_schema["properties"]["top_k"]
    assert top_k["minimum"] == 1
    assert top_k["maximum"] == 20


def test_no_resources_or_prompts_are_exposed(server):
    assert asyncio.run(server.list_resources()) == []
    assert asyncio.run(server.list_resource_templates()) == []
    assert asyncio.run(server.list_prompts()) == []
