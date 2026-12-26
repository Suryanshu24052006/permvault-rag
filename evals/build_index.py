"""Rebuild every collection on the disposable server. Kept apart from the code that searches, so
that code never holds a raw Qdrant client."""

from pathlib import Path

from permvault_core.metadata import MetadataStore
from qdrant_client import QdrantClient

from pipelines.ingest.bundle import load_bundles
from pipelines.ingest.index import index_bundles
from pipelines.ingest.kaggle_embed_visual import VARIANTS, upload_shards
from pipelines.retrieve.encoders import DenseEncoder


def rebuild(
    url: str, bundles: Path, shards: Path, metadata: MetadataStore, dense: DenseEncoder
) -> None:
    client = QdrantClient(url=url, timeout=120)
    for name in ("chunks", *(f"pages_{v}" for v in VARIANTS)):
        client.delete_collection(name)
    index_bundles(bundles, metadata, client, dense)
    expected = sum(len(b.pages) for _, b in load_bundles(bundles))
    for variant in VARIANTS:
        if upload_shards(client, bundles, shards, variant) != expected:
            raise SystemExit("some pages have no embeddings; finish the Kaggle run first")
    client.close()
