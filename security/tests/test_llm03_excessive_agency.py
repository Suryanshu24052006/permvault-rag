"""LLM03 Excessive agency: nothing reachable by a model or an MCP client can write."""

import ast
import asyncio
from pathlib import Path
from unittest.mock import MagicMock

from permvault_api.main import create_app
from permvault_api.settings import Settings
from permvault_mcp.server import build_server

ROOT = Path(__file__).parents[2]


def test_mcp_has_two_read_only_tools():
    tools = asyncio.run(build_server(MagicMock()).list_tools())
    assert {t.name for t in tools} == {"query_documents", "get_document_outline"}
    assert all(t.annotations.read_only_hint for t in tools)


def test_mcp_server_has_no_path_to_the_stores():
    """It may import the MCP SDK, httpx and pydantic, but nothing that can open a store."""
    source = (ROOT / "apps/mcp-server/permvault_mcp/server.py").read_text("utf-8")
    modules = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[0])
    assert modules <= {"argparse", "os", "typing", "httpx", "mcp", "pydantic"}


def test_api_has_no_write_routes():
    app = create_app(Settings(jwt_secret="x" * 40, env="demo"))
    routes = {(m, r.path) for r in _routes(app.router.routes) for m in r.methods}
    assert {(m, p) for m, p in routes if m not in {"GET", "HEAD"}} == {
        ("POST", "/v1/query"),
        ("POST", "/v1/search"),
        ("POST", "/v1/demo/token"),
    }


def _routes(routes):
    for route in routes:
        if getattr(route, "methods", None):
            yield route
        else:
            nested = getattr(route, "routes", None) or getattr(
                getattr(route, "original_router", None), "routes", []
            )
            yield from _routes(nested)


def test_model_requests_never_offer_tools():
    source = (ROOT / "agents/graph/llm.py").read_text("utf-8")
    keys = {n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant)}
    assert not keys & {"tools", "tool_choice", "functions", "function_call"}
