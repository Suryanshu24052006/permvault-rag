"""Shared fixtures. Tests marked `qdrant` use a disposable server at QDRANT_TEST_URL.

They delete and recreate collections, so never point that variable at real data. Without it they
are skipped, unless REQUIRE_QDRANT=1 (as in CI), where a skip would hide a hole.
"""

import json
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from permvault_api.auth import issue_token
from permvault_api.main import create_app
from permvault_api.metrics import Metrics
from permvault_api.services import Services
from permvault_api.settings import Settings
from permvault_core.acl import AclContext
from permvault_core.bm25 import Bm25Index
from permvault_core.metadata import MetadataStore
from permvault_core.store import PagesVariant, SecuredStore
from qdrant_client import QdrantClient

from agents.graph.graph import AgentDeps
from agents.graph.llm import LlmClient, StubLlm
from pipelines.ingest.bundle import load_bundles
from pipelines.ingest.index import index_bundles
from pipelines.ingest.kaggle_embed_visual import VARIANTS, upload_shards
from pipelines.retrieve.encoders import HashingDense, HashingVisual, OverlapReranker
from pipelines.retrieve.latency import LatencyTracker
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

    def pipeline(
        self,
        variant: PagesVariant = "bin",
        *,
        visual: bool = True,
        latency: LatencyTracker | None = None,
    ) -> RetrievalPipeline:
        return RetrievalPipeline(
            SecuredStore(self.client, self.bm25, pages_variant=variant),
            self.metadata,
            HashingDense(),
            OverlapReranker(),
            HashingVisual() if visual else None,
            latency,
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


SETTINGS = Settings(jwt_secret="test-only-" + "x" * 40, env="demo")


def bearer(ctx: AclContext) -> dict[str, str]:
    token = issue_token(
        SETTINGS, user_id=ctx.user_id, tenant_id=ctx.tenant_id, roles=sorted(ctx.roles)
    )
    return {"Authorization": f"Bearer {token}"}


def sse_events(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


@pytest.fixture
def make_client(indexed: "Indexed") -> Iterator[Callable[..., TestClient]]:
    """An API over the demo corpus, with any model client and settings."""
    with ExitStack() as stack:

        def make(llm: LlmClient | None = None, settings: Settings = SETTINGS) -> TestClient:
            def services(_: Settings, metrics: Metrics) -> Services:
                pipeline = indexed.pipeline(latency=LatencyTracker(metrics.observe_stage))
                agent = AgentDeps(pipeline.search, llm or StubLlm())
                return Services(indexed.metadata, pipeline, agent)

            app = create_app(settings, services)
            return stack.enter_context(TestClient(app, raise_server_exceptions=False))

        yield make


@pytest.fixture
def client(make_client: Callable[..., TestClient]) -> TestClient:
    return make_client()


@pytest.fixture(scope="session")
def indexed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Indexed]:
    url = os.environ.get("QDRANT_TEST_URL")
    if not url:
        if os.environ.get("REQUIRE_QDRANT") == "1":
            pytest.fail("REQUIRE_QDRANT=1 but QDRANT_TEST_URL is not set")
        pytest.skip("QDRANT_TEST_URL is not set")
    client = QdrantClient(url=url, timeout=30)
    with ThreadPoolExecutor() as pool:  # collection changes are slow and independent
        list(pool.map(client.delete_collection, ["chunks", *(f"pages_{v}" for v in VARIANTS)]))
    folder = tmp_path_factory.mktemp("index")
    metadata = MetadataStore(folder / "test.db")
    fake_shards(folder)
    with ThreadPoolExecutor() as pool:
        uploads = [pool.submit(upload_shards, client, DEMO, folder, v) for v in VARIANTS]
        index_bundles(DEMO, metadata, client, HashingDense())
        for upload in uploads:
            upload.result()
    bm25 = Bm25Index()
    bm25.add(metadata.lexical_docs())
    yield Indexed(client, metadata, bm25)
    metadata.close()
    client.close()
