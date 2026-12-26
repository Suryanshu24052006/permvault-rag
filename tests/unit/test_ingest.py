from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from pipelines.ingest.bundle import Bundle, load_bundles, make_doc_id
from pipelines.ingest.chunk import MAX_CHARS, split_table, split_text
from pipelines.ingest.kaggle_embed_visual import BATCH_SIZE, pool_rows
from pipelines.models import ChecksumError, load_lock, verify_files

DEMO = Path(__file__).parents[2] / "demo" / "parsed"


@pytest.fixture(scope="module")
def bundles():
    return {b.title: (folder, b) for folder, b in load_bundles(DEMO)}


def test_parsed_table_has_otsl_and_doclang(bundles):
    folder, bundle = bundles["Acme Q3 FY26 financial results"]
    tables = [c for c in bundle.chunks if c.kind == "table"]
    assert len(tables) == 1
    assert "<fcel>" in tables[0].table_otsl
    assert "Warehouse automation" in tables[0].text
    doclang = (folder / "document.dclg.xml").read_text("utf-8")
    assert doclang.startswith("<doclang")
    assert "<fcel/>" in doclang
    assert (folder / "document.json").is_file()


def test_every_page_has_an_image(bundles):
    for folder, bundle in bundles.values():
        for page in bundle.pages:
            assert (folder / page.image).read_bytes().startswith(b"\x89PNG")


def test_boxes_line_up_on_a_landscape_page(bundles):
    """The table's dark grid must lie inside its box, and the page below it must be blank."""
    from PIL import Image

    folder, bundle = bundles["Acme board compensation memo"]
    table = next(c for c in bundle.chunks if c.kind == "table")
    page = next(p for p in bundle.pages if p.page == table.page)
    assert page.width > page.height
    ink = np.array(Image.open(folder / page.image).convert("L")) < 200
    height, width = ink.shape
    ys, xs = np.nonzero(ink[: int(height * 0.9)])  # leave out the footer
    box = table.bbox
    assert xs.min() / width == pytest.approx(box.x0, abs=0.01)
    assert xs.max() / width == pytest.approx(box.x1, abs=0.01)
    assert ys.max() / height == pytest.approx(box.y1, abs=0.01)


def test_same_file_in_two_tenants_gets_two_ids():
    assert make_doc_id("acme", "f" * 64) != make_doc_id("globex", "f" * 64)


@pytest.mark.parametrize(
    "change", [{"allowed_roles": []}, {"allowed_roles": [" "]}, {"tenant_id": ""}]
)
def test_a_bundle_without_labels_is_refused(bundles, change):
    _, bundle = next(iter(bundles.values()))
    with pytest.raises(ValidationError):
        Bundle.model_validate({**bundle.model_dump(), **change})


def test_split_text_keeps_every_word():
    text = " ".join(f"word{i}" for i in range(1000))
    pieces = split_text(text)
    assert max(map(len, pieces)) <= MAX_CHARS
    assert " ".join(pieces) == text


def test_split_text_handles_one_endless_word():
    pieces = split_text("x" * (MAX_CHARS * 2 + 5))
    assert [len(p) for p in pieces] == [MAX_CHARS, MAX_CHARS, 5]


def test_split_table_repeats_the_header():
    header = "| a | b |\n|---|---|"
    rows = [f"| {i} | {'v' * 50} |" for i in range(100)]
    pieces = split_table("\n".join([header, *rows]))
    assert len(pieces) > 1
    assert all(p.startswith(header) and len(p) <= MAX_CHARS for p in pieces)
    assert sum(p.count("vvv |") for p in pieces) == 100


@pytest.mark.parametrize(("rows", "columns"), [(3, 5), (5, 3), (1, 4)])
def test_pooling_uses_the_real_grid(rows, columns):
    dim = rows + 2
    patches = np.repeat(np.eye(rows, dim), columns, axis=0)  # row i points along axis i
    special = np.eye(dim)[-2:]
    vectors = np.concatenate([special[:1], patches, special[1:]])
    mask = np.array([False] + [True] * (rows * columns) + [False])
    pooled = pool_rows(vectors, mask, rows, columns)
    assert pooled.shape == (rows + 2, dim)
    assert np.allclose(pooled[:rows], np.eye(rows, dim))
    assert np.allclose(pooled[rows:], special)


def test_pooling_rejects_a_grid_that_does_not_fit():
    with pytest.raises(ValueError, match="grid"):
        pool_rows(np.ones((7, 4)), np.ones(7, dtype=bool), 2, 3)


def test_batch_size_fits_a_t4():
    assert BATCH_SIZE == 4


def test_checksum_mismatch_is_caught(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"tampered")
    with pytest.raises(ChecksumError, match="does not match"):
        verify_files(tmp_path, {"model.onnx": "0" * 64})
    with pytest.raises(ChecksumError, match="missing"):
        verify_files(tmp_path, {"absent.onnx": "0" * 64})


def test_kaggle_script_and_lockfile_pin_the_same_model():
    from pipelines.ingest import kaggle_embed_visual as script

    entry = load_lock()["colqwen2-v1.0"]
    assert (entry["repo"], entry["revision"]) == (script.MODEL, script.REVISION)
