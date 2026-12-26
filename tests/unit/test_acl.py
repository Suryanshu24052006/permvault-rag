"""Specification: access filters are mandatory, applied before scoring, and fail closed."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from permvault_core.acl import AclContext, AclPredicate, MissingAclError
from permvault_core.bm25 import Bm25Index, LexicalDoc
from permvault_core.store import SecuredStore
from qdrant_client import models

FINANCE = AclContext(tenant_id="acme", user_id="user_finance", roles=frozenset({"finance"}))
INTERN = AclContext(tenant_id="acme", user_id="user_intern", roles=frozenset({"intern"}))
ADMIN = AclContext(tenant_id="acme", user_id="admin", roles=frozenset({"admin"}))

VALID_CLAIMS = {"sub": "user_finance", "tenant_id": "acme", "roles": ["finance"]}

# Contexts that skipped validation, as a bug or a careless caller might produce.
BROKEN_CONTEXTS = [
    None,
    AclContext.model_construct(tenant_id="", user_id="u", roles=frozenset({"finance"})),
    AclContext.model_construct(tenant_id="acme", user_id="u", roles=frozenset()),
    AclContext.model_construct(tenant_id="acme", user_id="", roles=frozenset({"finance"})),
]


def doc(chunk_id: str, text: str, tenant: str = "acme", roles: tuple[str, ...] = ("finance",)):
    return LexicalDoc(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        page=1,
        tenant_id=tenant,
        allowed_roles=frozenset(roles),
        text=text,
    )


def qdrant_returning(*payloads: dict[str, Any]) -> MagicMock:
    client = MagicMock()
    client.query_points.return_value.points = [
        MagicMock(score=0.9, payload=payload) for payload in payloads
    ]
    return client


def assert_filter_is_complete(query_filter: models.Filter, ctx: AclContext) -> None:
    conditions = {c.key: c.match for c in query_filter.must}
    assert set(conditions) == {"tenant_id", "allowed_roles"}
    assert conditions["tenant_id"].value == ctx.tenant_id
    assert set(conditions["allowed_roles"].any) == set(ctx.roles)
    assert not query_filter.should


# --- claims ---------------------------------------------------------------------------------


def test_valid_claims_become_a_context():
    assert AclContext.from_claims(VALID_CLAIMS) == FINANCE


@pytest.mark.parametrize("missing", ["sub", "tenant_id", "roles"])
def test_missing_claim_fails_closed(missing):
    claims = {k: v for k, v in VALID_CLAIMS.items() if k != missing}
    with pytest.raises(MissingAclError):
        AclContext.from_claims(claims)


@pytest.mark.parametrize(
    "override",
    [
        {"tenant_id": ""},
        {"tenant_id": "   "},
        {"tenant_id": None},
        {"tenant_id": ["acme", "globex"]},
        {"roles": []},
        {"roles": [""]},
        {"roles": None},
        {"roles": "finance"},
        {"roles": [1]},
        {"sub": ""},
    ],
)
def test_malformed_claim_fails_closed(override):
    with pytest.raises(MissingAclError):
        AclContext.from_claims({**VALID_CLAIMS, **override})


# --- predicate ------------------------------------------------------------------------------


@pytest.mark.parametrize("ctx", BROKEN_CONTEXTS)
def test_predicate_refuses_a_broken_context(ctx):
    with pytest.raises(MissingAclError):
        AclPredicate.from_context(ctx)


def test_qdrant_filter_requires_tenant_and_role():
    assert_filter_is_complete(AclPredicate.from_context(FINANCE).to_qdrant(), FINANCE)


@pytest.mark.parametrize("ctx", [FINANCE, INTERN, ADMIN])
def test_no_identity_can_cross_tenants(ctx):
    predicate = AclPredicate.from_context(ctx)
    assert not predicate.allows("globex", ["finance", "intern", "admin"])


def test_admin_has_no_bypass():
    predicate = AclPredicate.from_context(ADMIN)
    assert not predicate.allows("acme", ["finance"])
    assert predicate.allows("acme", ["finance", "admin"])


def test_document_without_roles_is_visible_to_nobody():
    assert not AclPredicate.from_context(FINANCE).allows("acme", [])


# --- store: Qdrant --------------------------------------------------------------------------


@pytest.mark.parametrize("ctx", BROKEN_CONTEXTS)
def test_store_never_touches_a_backend_without_a_context(ctx):
    client, bm25 = MagicMock(), MagicMock()
    store = SecuredStore(client, bm25)
    calls = [
        lambda: store.search_bm25(ctx, "revenue", limit=5),
        lambda: store.search_dense(ctx, [0.1] * 384, limit=5),
        lambda: store.search_visual(ctx, [[0.1] * 128], limit=5),
    ]
    for call in calls:
        with pytest.raises(MissingAclError):
            call()
    assert client.mock_calls == []
    assert bm25.mock_calls == []


def test_dense_query_is_filtered_before_scoring():
    client = qdrant_returning()
    SecuredStore(client, Bm25Index()).search_dense(FINANCE, [0.1] * 384, limit=5)
    assert_filter_is_complete(client.query_points.call_args.kwargs["query_filter"], FINANCE)


def test_visual_query_filters_the_prefetch_and_the_rescore():
    client = qdrant_returning()
    SecuredStore(client, Bm25Index()).search_visual(FINANCE, [[0.1] * 128], limit=5)
    kwargs = client.query_points.call_args.kwargs
    assert_filter_is_complete(kwargs["query_filter"], FINANCE)
    prefetches = kwargs["prefetch"]
    prefetches = prefetches if isinstance(prefetches, list) else [prefetches]
    assert prefetches
    for prefetch in prefetches:
        assert_filter_is_complete(prefetch.filter, FINANCE)
        assert prefetch.using == "pooled_rows"
    assert kwargs["using"] == "original"


def test_visual_query_rescores_quantized_vectors():
    client = qdrant_returning()
    SecuredStore(client, Bm25Index()).search_visual(FINANCE, [[0.1] * 128], limit=5)
    quantization = client.query_points.call_args.kwargs["search_params"].quantization
    assert quantization.rescore is True
    assert quantization.oversampling == 2.0


def test_store_rejects_a_foreign_hit_even_if_the_backend_returns_one():
    foreign = {
        "tenant_id": "globex",
        "allowed_roles": ["finance"],
        "doc_id": "d",
        "page": 1,
        "chunk_id": "c",
    }
    store = SecuredStore(qdrant_returning(foreign), Bm25Index())
    with pytest.raises(PermissionError):
        store.search_dense(FINANCE, [0.1] * 384, limit=5)


# --- store: BM25 ----------------------------------------------------------------------------


def bm25_scores(index: Bm25Index, ctx: AclContext, question: str) -> dict[str, float]:
    hits = SecuredStore(MagicMock(), index).search_bm25(ctx, question, limit=10)
    return {hit.chunk_id: hit.score for hit in hits}


def test_bm25_returns_only_permitted_chunks():
    index = Bm25Index()
    index.add(
        [
            doc("mine", "quarterly revenue grew"),
            doc("other-role", "quarterly revenue secret", roles=("admin",)),
            doc("other-tenant", "quarterly revenue secret", tenant="globex"),
        ]
    )
    assert set(bm25_scores(index, FINANCE, "revenue")) == {"mine"}


def test_hidden_documents_do_not_change_visible_bm25_scores():
    visible = [doc("a", "revenue grew in the quarter"), doc("b", "headcount was flat")]
    alone, shared = Bm25Index(), Bm25Index()
    alone.add(visible)
    shared.add(visible)
    shared.add(
        [doc(f"g{i}", "revenue " * (i + 1), tenant="globex") for i in range(20)]
        + [doc(f"r{i}", "revenue " * (i + 1), roles=("admin",)) for i in range(20)]
    )
    assert bm25_scores(alone, FINANCE, "revenue quarter") == bm25_scores(
        shared, FINANCE, "revenue quarter"
    )


@pytest.mark.parametrize("question", ["", "?!", "🙂", "the", "राजस्व"])
def test_bm25_handles_questions_without_matching_terms(question):
    index = Bm25Index()
    index.add([doc("a", "revenue grew")])
    assert bm25_scores(index, FINANCE, question) == {}


def test_bm25_ranks_the_better_match_first():
    index = Bm25Index()
    index.add(
        [
            doc("weak", "revenue is mentioned once among many other unrelated words here"),
            doc("strong", "net revenue revenue growth"),
            doc("none", "headcount was flat"),
        ]
    )
    scores = bm25_scores(index, FINANCE, "net revenue")
    assert list(scores) == ["strong", "weak"]
    assert scores["strong"] > scores["weak"] > 0
