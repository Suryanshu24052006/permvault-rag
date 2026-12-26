"""LLM04 Supply chain: models, actions and images are pinned, and tampering is caught."""

import pytest

from security.verify_checksums import action_problems, image_problems, repository_problems


def test_everything_in_the_repository_is_pinned():
    assert repository_problems() == []


@pytest.mark.parametrize("use", ["actions/checkout@v4", "actions/checkout@main", "org/x@abc123"])
def test_a_movable_action_is_caught(use):
    assert action_problems(f"steps:\n  - uses: {use}\n", "ci.yml")


@pytest.mark.parametrize(
    "line", ["image: qdrant/qdrant:v1.21.0", "FROM python:3.13-slim", "FROM node:22 AS build"]
)
def test_a_movable_image_is_caught(line):
    assert image_problems(line, "Dockerfile")


def test_a_build_stage_is_not_mistaken_for_an_image():
    text = f"FROM node:22@sha256:{'a' * 64} AS build\nFROM build\n"
    assert image_problems(text, "Dockerfile") == []


def test_a_tampered_model_is_refused_at_load(tmp_path, monkeypatch):
    from pipelines import models

    name = "ms-marco-MiniLM-L-6-v2"
    for file in models.load_lock()[name]["files"]:
        path = tmp_path / name / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not the real model")
    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    with pytest.raises(models.ChecksumError):
        models.ensure_model(name)
