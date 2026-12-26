"""Retrieval over the demo corpus on a real Qdrant."""

import pytest
from permvault_core.store import SecuredStore

from conftest import IDENTITIES
from pipelines.ingest.index import index_bundles
from pipelines.retrieve.encoders import HashingDense, HashingVisual
from pipelines.retrieve.pipeline import STAGES

pytestmark = pytest.mark.qdrant
VARIANTS = ["fp32", "int8", "bin"]
MODES = list(STAGES)


def titles(response):
    return [hit.title for hit in response.hits]


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_right_page(indexed, mode):
    question = "warehouse automation segment revenue"
    response = indexed.pipeline().search(IDENTITIES["finance"], question, mode=mode)
    assert response.hits[0].title == "Acme Q3 FY26 financial results"
    assert response.hits[0].page == 1


@pytest.mark.parametrize("variant", VARIANTS)
def test_visual_search_works_in_every_storage_mode(indexed, variant):
    store = SecuredStore(indexed.client, indexed.bm25, pages_variant=variant)
    query = HashingVisual().embed_query("chief executive base salary target bonus stock award")
    hits = store.search_visual(IDENTITIES["admin"], query, limit=3)
    assert indexed.metadata.page(IDENTITIES["admin"], hits[0].doc_id, hits[0].page).title == (
        "Acme board compensation memo"
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_collections_use_the_configured_quantization(indexed, variant):
    config = indexed.client.get_collection(f"pages_{variant}").config.params.vectors
    assert config["original"].hnsw_config.m == 0
    quantization = config["original"].quantization_config
    if variant == "fp32":
        assert quantization is None
    else:
        inner = quantization.binary if variant == "bin" else quantization.scalar
        assert inner.always_ram is True


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_results_match_what_each_identity_may_see(indexed, mode, variant):
    for ctx in IDENTITIES.values():
        permitted = {d.doc_id for d in indexed.metadata.list_documents(ctx)}
        response = indexed.pipeline(variant).search(ctx, "revenue pay plan", top_k=20, mode=mode)
        assert {h.doc_id for h in response.hits} <= permitted


def test_intern_gets_nothing_from_restricted_documents(indexed):
    response = indexed.pipeline().search(IDENTITIES["intern"], "chief executive base salary")
    assert "Acme board compensation memo" not in titles(response)


def test_scores_and_ranks_are_reported_per_stage(indexed):
    response = indexed.pipeline().search(IDENTITIES["finance"], "operating margin")
    scores = response.hits[0].scores
    assert scores.bm25_rank == 1
    assert None not in (scores.bm25, scores.dense, scores.visual, scores.rerank)
    expected = sum(1 / (60 + r) for r in (scores.bm25_rank, scores.dense_rank, scores.visual_rank))
    assert scores.rrf == pytest.approx(expected)


def test_a_missing_visual_encoder_is_reported_not_hidden(indexed):
    response = indexed.pipeline(visual=False).search(IDENTITIES["finance"], "revenue")
    states = {s.stage: s.state for s in response.stages}
    assert states["visual"] == "disabled"
    assert states["bm25"] == states["dense"] == states["rrf"] == states["rerank"] == "ran"
    assert all(h.scores.visual is None for h in response.hits)


@pytest.mark.parametrize("top_k", [1, 3])
def test_top_k_is_respected(indexed, top_k):
    response = indexed.pipeline().search(IDENTITIES["finance"], "revenue", top_k=top_k)
    assert len(response.hits) == top_k


def test_indexing_twice_changes_nothing(indexed):
    from conftest import DEMO

    before = indexed.client.count("chunks").count
    index_bundles(DEMO, indexed.metadata, indexed.client, HashingDense())
    assert indexed.client.count("chunks").count == before
