"""Offline page embeddings with ColQwen2, sized for one Kaggle T4.

Standalone: needs only numpy, torch, transformers, pillow and qdrant-client. Attach the parsed
bundles as a Kaggle dataset, then:

    !pip install -q -U transformers qdrant-client
    !python kaggle_embed_visual.py --bundles /kaggle/input/bundles \\
        --questions /kaggle/input/bundles/questions.jsonl --out /kaggle/working/shards

It writes one .npz per document first and skips finished documents when rerun, so a dropped session
or a failed upload never costs GPU time twice. Upload is a separate step, from any machine:

    python kaggle_embed_visual.py --out shards --bundles bundles --upload --variant bin

T4 GPUs have no fast bfloat16, hence float16.
"""

import argparse
import json
import os
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

MODEL = "vidore/colqwen2-v1.0-hf"
REVISION = "ddc07d2317c80f75fc742b7362ee9ad1912908f9"
BATCH_SIZE = 4
DIM = 128
UPLOAD_BATCH = 16
VARIANTS = ("fp32", "int8", "bin")


def pool_rows(
    embeddings: np.ndarray, image_mask: np.ndarray, rows: int, columns: int
) -> np.ndarray:
    """Mean of each patch row, followed by the non-image tokens, all unit length.

    The grid differs per page in ColQwen2, so the caller passes the grid the processor used.
    """
    patches = embeddings[image_mask]
    if len(patches) != rows * columns:
        raise ValueError(f"{len(patches)} image tokens do not form a {rows}x{columns} grid")
    pooled = patches.reshape(rows, columns, -1).mean(axis=1)
    pooled = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
    return np.concatenate([pooled, embeddings[~image_mask]]).astype(np.float32)


def create_pages_collection(client: Any, variant: str) -> str:
    """`original` holds full multivectors without HNSW; `pooled_rows` is the HNSW first stage."""
    from qdrant_client import models as m

    quantization = {
        "fp32": None,
        "int8": m.ScalarQuantization(
            scalar=m.ScalarQuantizationConfig(type=m.ScalarType.INT8, always_ram=True)
        ),
        "bin": m.BinaryQuantization(binary=m.BinaryQuantizationConfig(always_ram=True)),
    }[variant]
    max_sim = m.MultiVectorConfig(comparator=m.MultiVectorComparator.MAX_SIM)
    name = f"pages_{variant}"
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config={
                "original": m.VectorParams(
                    size=DIM,
                    distance=m.Distance.COSINE,
                    multivector_config=max_sim,
                    hnsw_config=m.HnswConfigDiff(m=0),
                    quantization_config=quantization,
                    on_disk=quantization is not None,
                ),
                "pooled_rows": m.VectorParams(
                    size=DIM, distance=m.Distance.COSINE, multivector_config=max_sim
                ),
            },
        )
        create_acl_indexes(client, name)
    return name


def create_acl_indexes(client: Any, collection: str) -> None:
    from qdrant_client import models as m

    client.create_payload_index(
        collection,
        "tenant_id",
        m.KeywordIndexParams(type=m.KeywordIndexType.KEYWORD, is_tenant=True),
    )
    client.create_payload_index(collection, "allowed_roles", m.PayloadSchemaType.KEYWORD)
    client.create_payload_index(collection, "doc_id", m.PayloadSchemaType.KEYWORD)


def page_point_id(doc_id: str, page: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"permvault/{doc_id}/{page}"))


def read_bundles(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    paths = sorted(root.glob("**/bundle.json"))
    if not paths:
        raise SystemExit(f"no bundle.json under {root}")
    return [(p.parent, json.loads(p.read_text("utf-8"))) for p in paths]


def batches(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def load_model() -> tuple[Any, Any]:
    import torch
    from transformers import ColQwen2ForRetrieval, ColQwen2Processor

    if not torch.cuda.is_available():
        raise SystemExit("no GPU found; on Kaggle choose the T4 accelerator")
    model = ColQwen2ForRetrieval.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, device_map="cuda:0"
    ).eval()
    return model, ColQwen2Processor.from_pretrained(MODEL, revision=REVISION)


def embed_questions(model: Any, processor: Any, questions: Path, out: Path) -> None:
    """One multivector per question, in file order, so evaluation needs no local GPU."""
    import torch

    target = out / "questions.npz"
    if target.exists():
        return
    texts = [json.loads(line)["question"] for line in questions.read_text("utf-8").splitlines()]
    arrays: dict[str, np.ndarray] = {}
    for group in batches(list(enumerate(texts)), BATCH_SIZE):
        inputs = processor.process_queries(text=[t for _, t in group], return_tensors="pt")
        inputs = inputs.to("cuda:0")
        with torch.no_grad():
            output = model(**inputs).embeddings.float().cpu().numpy()
        attended = inputs["attention_mask"].cpu().numpy().astype(bool)
        for i, (number, _) in enumerate(group):
            arrays[str(number)] = output[i][attended[i]].astype(np.float32)
    partial = target.with_suffix(".partial.npz")
    np.savez(partial, **arrays)  # type: ignore[arg-type]
    partial.replace(target)
    print(f"{len(texts)} questions embedded")


def embed_bundles(
    model: Any, processor: Any, bundles: Path, out: Path, *, limit_pages: int | None = None
) -> None:
    import torch
    from PIL import Image

    merge = processor.image_processor.merge_size
    done = 0

    for folder, bundle in read_bundles(bundles):
        target = out / f"{bundle['doc_id']}.npz"
        if target.exists():
            continue
        arrays: dict[str, np.ndarray] = {}
        for group in batches(bundle["pages"], BATCH_SIZE):
            images = [Image.open(folder / p["image"]).convert("RGB") for p in group]
            inputs = processor.process_images(images=images, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                output = model(**inputs).embeddings.float().cpu().numpy()
            ids = inputs["input_ids"].cpu().numpy()
            attended = inputs["attention_mask"].cpu().numpy().astype(bool)
            grids = inputs["image_grid_thw"].cpu().numpy()
            for i, page in enumerate(group):
                vectors, tokens = output[i][attended[i]], ids[i][attended[i]]
                if not np.isfinite(vectors).all():
                    raise RuntimeError(f"{bundle['doc_id']} page {page['page']} overflowed float16")
                rows, columns = int(grids[i][1]) // merge, int(grids[i][2]) // merge
                pooled = pool_rows(vectors, tokens == processor.image_token_id, rows, columns)
                arrays[f"original_{page['page']}"] = vectors.astype(np.float16)
                arrays[f"pooled_{page['page']}"] = pooled
            done += len(group)
            print(f"{done} pages embedded", flush=True)
            if limit_pages and done >= limit_pages:
                print("dry run finished; nothing was saved")
                return
        partial = target.with_suffix(".partial.npz")
        np.savez(partial, **arrays)  # type: ignore[arg-type]
        partial.replace(target)


def upload_shards(client: Any, bundles: Path, shards: Path, variant: str) -> int:
    """Upload with the access labels from each bundle. A page without labels stops the upload."""
    from qdrant_client import models as m

    collection = create_pages_collection(client, variant)
    count = 0
    for _, bundle in read_bundles(bundles):
        if not bundle.get("tenant_id") or not bundle.get("allowed_roles"):
            raise SystemExit(f"{bundle['doc_id']} has no tenant or roles; refusing to upload it")
        shard = shards / f"{bundle['doc_id']}.npz"
        if not shard.exists():
            print(f"skipping {bundle['doc_id']}: no embeddings yet")
            continue
        with np.load(shard) as arrays:
            points = [
                m.PointStruct(
                    id=page_point_id(bundle["doc_id"], page["page"]),
                    vector={
                        "original": arrays[f"original_{page['page']}"].astype(np.float32).tolist(),
                        "pooled_rows": arrays[f"pooled_{page['page']}"].tolist(),
                    },
                    payload={
                        "tenant_id": bundle["tenant_id"],
                        "allowed_roles": bundle["allowed_roles"],
                        "doc_id": bundle["doc_id"],
                        "page": page["page"],
                    },
                )
                for page in bundle["pages"]
            ]
        for group in batches(points, UPLOAD_BATCH):
            client.upsert(collection, points=list(group), wait=True)
            count += len(group)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--questions", type=Path, help="questions.jsonl to embed as well")
    parser.add_argument("--dry-run", action="store_true", help="embed 4 pages and stop")
    parser.add_argument("--upload", action="store_true", help="upload finished shards")
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    args = parser.parse_args()
    if not args.upload:
        args.out.mkdir(parents=True, exist_ok=True)
        model, processor = load_model()
        if args.questions and not args.dry_run:
            embed_questions(model, processor, args.questions, args.out)
        limit = BATCH_SIZE if args.dry_run else None
        embed_bundles(model, processor, args.bundles, args.out, limit_pages=limit)
        return
    from qdrant_client import QdrantClient

    client = QdrantClient(
        url=os.environ["QDRANT_URL"], api_key=os.environ.get("QDRANT_API_KEY") or None, timeout=120
    )
    for variant in args.variant or VARIANTS:
        print(variant, upload_shards(client, args.bundles, args.out, variant), "pages")


if __name__ == "__main__":
    main()
