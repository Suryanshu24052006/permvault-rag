"""Shared fixtures. Tests marked `qdrant` use a disposable server at QDRANT_TEST_URL.

They delete and recreate collections, so never point that variable at real data. Without it they
are skipped, unless REQUIRE_QDRANT=1 (as in CI), where a skip would hide a hole.
"""

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from permvault_core.acl import AclContext
from permvault_core.bm25 import Bm25Index
from permvault_core.metadata import MetadataStore
from permvault_core.store import PagesVariant, SecuredStore
from qdrant_client import QdrantClient

from pipelines.ingest.bundle import load_bundles
from pipelines.ingest.index import index_bundles
from pipelines.ingest.kaggle_embed_visual import VARIANTS, upload_shards
from pipelines.retrieve.encoders import HashingDense, HashingVisual, OverlapReranker
from pipelines.retrieve.pipeline import RetrievalPipeline

DEMO = Path(__file__).parent / "demo" / "parsed"

IDENTITIES = {
    "finance": AclContext(tenant_id="acme", user_id="user_finance", roles=frozenset({"finance"})),
    "intern": AclContext(tenant_id="acme", user_id="user_intern", roles=frozenset({"intern"})),
    "admin": AclContext(tenant_id="acme", user_id="admin", roles=frozenset({"admin"})),
    "globex": AclContext(tenant_id="globex", user_id="g_admin", roles=frozenset({"admin"})),
}


@dataclass
class Indexed:
    client: QdrantClient
    metadata: MetadataStore
    bm25: Bm25Index

    def pipeline(self, variant: PagesVariant = "bin", *, visual: bool = True) -> RetrievalPipeline:
        return RetrievalPipeline(
            SecuredStore(self.client, self.bm25, pages_variant=variant),
            self.metadata,
            HashingDense(),
            OverlapReranker(),
            HashingVisual() if visual else None,
        )


def fake_shards(out: Path) -> None:
    """Page vectors made from page text, so visual search has a known right answer."""
    encoder = HashingVisual()
    for _, bundle in load_bundles(DEMO):
        arrays = {}
        for page in bundle.pages:
            text = " ".join(c.text for c in bundle.chunks if c.page == page.page)
            vectors = np.array(encoder.embed_query(text), dtype=np.float32)
            arrays[f"original_{page.page}"] = vectors
            arrays[f"pooled_{page.page}"] = vectors
        np.savez(out / f"{bundle.doc_id}.npz", **arrays)


@pytest.fixture(scope="session")
def indexed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Indexed]:
    url = os.environ.get("QDRANT_TEST_URL")
    if not url:
        if os.environ.get("REQUIRE_QDRANT") == "1":
            pytest.fail("REQUIRE_QDRANT=1 but QDRANT_TEST_URL is not set")
        pytest.skip("QDRANT_TEST_URL is not set")
    client = QdrantClient(url=url, timeout=30)
    for name in ("chunks", *(f"pages_{v}" for v in VARIANTS)):
        client.delete_collection(name)
    folder = tmp_path_factory.mktemp("index")
    metadata = MetadataStore(folder / "test.db")
    index_bundles(DEMO, metadata, client, HashingDense())
    fake_shards(folder)
    for variant in VARIANTS:
        upload_shards(client, DEMO, folder, variant)
    bm25 = Bm25Index()
    bm25.add(metadata.lexical_docs())
    yield Indexed(client, metadata, bm25)
    metadata.close()
    client.close()
