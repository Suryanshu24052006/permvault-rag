"""Evaluation data.

The quality corpus is TAT-DQA (test split, as published for ViDoRe): pages of financial reports,
each question answered by one page. Licence CC-BY-4.0. Every page becomes its own document. Tenants
and roles do not exist in the source; a seeded rule assigns them here.

Usage: python -m evals.dataset            download, read the pages with OCR, write data/evals/tatdqa
It can be stopped and started again; finished pages are kept.
"""

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from permvault_core.acl import AclContext

from pipelines.ingest.bundle import load_bundles, make_doc_id
from pipelines.retrieve.encoders import HashingVisual

NAME = "vidore/tatdqa_test"
REVISION = "b46fea43695e14697510104a3331d9e88683a416"
LICENSE = "CC-BY-4.0"
FOLDER = Path("data/evals/tatdqa")
TENANTS = ("northwind", "contoso")


@dataclass(frozen=True, slots=True)
class Question:
    question: str
    page_id: str  # "<doc_id>:<page>"
    identity: AclContext


def assign_access(image_name: str) -> tuple[str, list[str]]:
    """Half the pages to each tenant. Analysts see their whole tenant, trainees half of it."""
    digest = hashlib.sha256(f"permvault-eval-v1/{image_name}".encode()).digest()
    roles = ["analyst", "trainee"] if digest[1] % 2 else ["analyst"]
    return TENANTS[digest[0] % 2], roles


def load_questions(path: Path) -> list[Question]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    return [
        Question(
            row["question"],
            row["page_id"],
            AclContext(tenant_id=row["tenant_id"], user_id="eval", roles=frozenset([row["role"]])),
        )
        for row in rows
    ]


def fake_shards(bundles: Path, out: Path) -> None:
    """Page vectors made from page text, so visual search has a known right answer. Tests only."""
    encoder = HashingVisual()
    for _, bundle in load_bundles(bundles):
        arrays: dict[str, np.ndarray] = {}
        for page in bundle.pages:
            text = " ".join(c.text for c in bundle.chunks if c.page == page.page)
            vectors = np.array(encoder.embed_query(text), dtype=np.float32)
            arrays[f"original_{page.page}"] = vectors
            arrays[f"pooled_{page.page}"] = vectors
        np.savez(out / f"{bundle.doc_id}.npz", **arrays)  # type: ignore[arg-type]


def _rows() -> Iterator[dict[str, object]]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    folder = snapshot_download(
        NAME, repo_type="dataset", revision=REVISION, allow_patterns="*.parquet"
    )
    for path in sorted(Path(folder).rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=64, columns=["query", "image_filename", "image"]
        ):
            yield from batch.to_pylist()


def prepare(folder: Path, limit: int | None) -> None:
    from pipelines.ingest.parse import make_converter, parse_file

    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    pages: dict[str, tuple[Path, str]] = {}
    questions = []
    for row in _rows():
        name, image, query = str(row["image_filename"]), row["image"], row["query"]
        if name not in pages:
            if limit and len(pages) >= limit:
                continue
            data = image["bytes"]  # type: ignore[index]
            digest = hashlib.sha256(data).hexdigest()
            path = images / f"{digest[:16]}.png"
            if not path.exists():
                path.write_bytes(data)
            pages[name] = (path, make_doc_id(assign_access(name)[0], digest))
        if query:
            tenant, _ = assign_access(name)
            questions.append(
                {
                    "question": str(query),
                    "page_id": f"{pages[name][1]}:1",
                    "tenant_id": tenant,
                    "role": "analyst",
                }
            )

    converter = make_converter()
    for number, (name, (path, doc_id)) in enumerate(pages.items(), start=1):
        if not (folder / "parsed" / doc_id / "bundle.json").exists():
            tenant, roles = assign_access(name)
            parse_file(
                path,
                tenant_id=tenant,
                allowed_roles=roles,
                title=f"Report page {number}",
                out_root=folder / "parsed",
                converter=converter,
            )
        print(f"{number}/{len(pages)} pages read", flush=True)
    text = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    (folder / "parsed" / "questions.jsonl").write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(questions)} questions over {len(pages)} pages in {folder / 'parsed'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-pages", type=int, help="a small subset, to try the pipeline")
    args = parser.parse_args()
    folder = FOLDER if args.limit_pages is None else FOLDER.with_name("tatdqa-sample")
    prepare(folder, args.limit_pages)


if __name__ == "__main__":
    main()
