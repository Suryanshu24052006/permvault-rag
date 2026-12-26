"""Specification: reciprocal rank fusion, score = sum of 1 / (k + rank), ranks from 1, k = 60."""

import pytest
from pipelines.retrieve.rrf import rrf_fuse


def test_first_in_two_lists():
    assert dict(rrf_fuse({"bm25": ["a"], "dense": ["a"]}))["a"] == pytest.approx(2 / 61)


def test_third_in_one_list():
    assert dict(rrf_fuse({"bm25": ["x", "y", "a"]}))["a"] == pytest.approx(1 / 63)


def test_agreement_beats_a_single_first_place():
    fused = rrf_fuse({"bm25": ["a", "b"], "dense": ["c", "b"], "visual": ["d", "b"]})
    assert fused[0][0] == "b"
    assert fused[0][1] == pytest.approx(3 / 62)


def test_result_is_sorted_by_score_then_id():
    assert [i for i, _ in rrf_fuse({"bm25": ["z", "m"], "dense": ["a", "m"]})] == ["m", "a", "z"]


def test_order_of_the_input_lists_does_not_matter():
    one = rrf_fuse({"bm25": ["a", "b"], "dense": ["c"]})
    two = rrf_fuse({"dense": ["c"], "bm25": ["a", "b"]})
    assert one == two


def test_empty_lists_are_ignored():
    assert rrf_fuse({"bm25": ["a"], "dense": []}) == rrf_fuse({"bm25": ["a"]})
    assert rrf_fuse({}) == []


def test_k_can_be_changed():
    assert dict(rrf_fuse({"bm25": ["a"]}, k=0))["a"] == pytest.approx(1.0)


def test_negative_k_is_rejected():
    with pytest.raises(ValueError):
        rrf_fuse({"bm25": ["a"]}, k=-1)


def test_duplicate_id_in_one_list_is_rejected():
    with pytest.raises(ValueError):
        rrf_fuse({"bm25": ["a", "a"]})
