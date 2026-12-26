"""LLM09 Vector and embedding weaknesses: the static check catches what it claims to catch."""

import pytest

from security.acl_ast_check import check_source, main

GOOD_STORE = """
class S:
    def search(self, ctx, v):
        acl = AclPredicate.from_context(ctx)
        return self.c.query_points(
            prefetch=models.Prefetch(query=v, filter=acl.to_qdrant()),
            query=v, query_filter=acl.to_qdrant())
"""


def test_the_repository_passes():
    assert main([]) == 0


def test_a_correct_store_passes():
    assert check_source(GOOD_STORE, is_store=True) == []


@pytest.mark.parametrize(
    "change",
    [
        ("query=v, query_filter=acl.to_qdrant()", "query=v"),
        ("query=v, query_filter=acl.to_qdrant()", "query=v, query_filter=None"),
        ("query=v, query_filter=acl.to_qdrant()", "query=v, query_filter=models.Filter()"),
        ("query=v, query_filter=acl.to_qdrant()", "query=v, **kwargs"),
        ("query=v, filter=acl.to_qdrant()", "query=v"),
        ("AclPredicate.from_context(ctx)", "AclPredicate('acme', roles)"),
        (
            "acl = AclPredicate.from_context(ctx)",
            "acl = AclPredicate.from_context(ctx); acl = Fake()",
        ),
        ("query_points", "scroll"),
    ],
)
def test_a_store_with_a_hole_is_caught(change):
    source = GOOD_STORE.replace(*change)
    assert source != GOOD_STORE
    assert check_source(source, is_store=True)


def test_filter_built_after_the_query_is_caught():
    source = """
def search(self, ctx, v):
    result = self.c.query_points(query=v, query_filter=acl.to_qdrant())
    acl = AclPredicate.from_context(ctx)
    return result
"""
    assert check_source(source, is_store=True)


def test_bm25_query_without_a_predicate_is_caught():
    source = "def f(self, q):\n    return self.b.search(LexicalQuery(text=q, acl=None, limit=1))"
    assert check_source(source, is_store=True)


@pytest.mark.parametrize(
    "source",
    [
        "client.query_points('chunks')",
        "client.scroll('chunks')",
        "run = client.query_points\nrun('chunks')",
        "getattr(client, 'query_points')('chunks')",
        "from qdrant_client import QdrantClient\nQdrantClient().search('chunks')",
        "from qdrant_client import QdrantClient\nQdrantClient().retrieve('chunks', [1])",
        "httpx.post(f'{url}/collections/chunks/points/query')",
        "index.search(LexicalQuery(text='q', acl=acl, limit=1))",
    ],
)
def test_queries_outside_the_store_are_caught(source):
    assert check_source(source, is_store=False)


def test_ordinary_code_is_not_flagged():
    source = "import re\nre.search('a', 'b')\n'abc'.count('a')\nstore.search_dense(ctx, v, limit=1)"
    assert check_source(source, is_store=False) == []
