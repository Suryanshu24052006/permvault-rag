"""Load bundles into SQLite and Qdrant. Safe to run again: each document is replaced whole.

Usage: python -m pipelines.ingest.index demo/parsed
"""

import argparse
import os
import uuid
from pathlib import Path

from permvault_core.metadata import ChunkRecord, DocumentRecord, MetadataStore, PageRecord
from permvault_core.store import CHUNKS_COLLECTION
from qdrant_client import QdrantClient, models

from pipelines.ingest.bundle import Bundle, load_bundles
from pipelines.ingest.kaggle_embed_visual import create_acl_indexes
from pipelines.retrieve.encoders import DenseEncoder, make_dense

UPSERT_BATCH = 128


def ensure_chunks_collection(client: QdrantClient, dim: int) -> None:
    if client.collection_exists(CHUNKS_COLLECTION):
        return
    client.create_collection(
        CHUNKS_COLLECTION,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
    )
    create_acl_indexes(client, CHUNKS_COLLECTION)


def search_text(title: str, heading: str, text: str) -> str:
    return "\n".join(part for part in (title, heading, text) if part)


def to_record(folder: Path, bundle: Bundle) -> DocumentRecord:
    return DocumentRecord(
        doc_id=bundle.doc_id,
        tenant_id=bundle.tenant_id,
        allowed_roles=frozenset(bundle.allowed_roles),
        title=bundle.title,
        source_sha256=bundle.source_sha256,
        parser_version=bundle.parser_version,
        pages=[
            PageRecord(p.page, p.width, p.height, str((folder / p.image).resolve()))
            for p in bundle.pages
        ],
        chunks=[
            ChunkRecord(
                c.chunk_id, c.page, c.ordinal, c.kind, c.text, c.table_otsl, c.heading_path, c.bbox
            )
            for c in bundle.chunks
        ],
    )


def index_bundles(
    root: Path, metadata: MetadataStore, client: QdrantClient, dense: DenseEncoder
) -> int:
    ensure_chunks_collection(client, dense.dim)
    bundles = load_bundles(root)
    for folder, bundle in bundles:
        texts = [search_text(bundle.title, c.heading_path, c.text) for c in bundle.chunks]
        vectors = dense.embed_documents(texts) if texts else []
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"permvault/{chunk.chunk_id}")),
                vector={"dense": vector},
                payload={
                    "tenant_id": bundle.tenant_id,
                    "allowed_roles": bundle.allowed_roles,
                    "doc_id": bundle.doc_id,
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                    "kind": chunk.kind,
                },
            )
            for chunk, vector in zip(bundle.chunks, vectors, strict=True)
        ]
        client.delete(
            CHUNKS_COLLECTION,
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id", match=models.MatchValue(value=bundle.doc_id)
                    )
                ]
            ),
        )
        for start in range(0, len(points), UPSERT_BATCH):
            client.upsert(CHUNKS_COLLECTION, points[start : start + UPSERT_BATCH], wait=True)
        metadata.replace_document(to_record(folder, bundle))
    return len(bundles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path)
    args = parser.parse_args()
    client = QdrantClient(
        url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"),
        api_key=os.environ.get("QDRANT_API_KEY") or None,
    )
    metadata = MetadataStore(Path(os.environ.get("PERMVAULT_DB", "data/permvault.db")))
    print(f"indexed {index_bundles(args.bundles, metadata, client, make_dense())} documents")


if __name__ == "__main__":
    main()
