"""The only module that may query Qdrant or BM25.

Each method takes the caller's AclContext and turns it into a filter before calling a backend.
security/acl_ast_check.py enforces that no other module queries Qdrant and that every call here,
including each prefetch, carries that filter.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

from qdrant_client import QdrantClient, models

from permvault_core.acl import AclContext, AclPredicate
from permvault_core.bm25 import Bm25Index, LexicalQuery

CHUNKS_COLLECTION = "chunks"
PREFETCH_LIMIT = 100
OVERSAMPLING = 2.0
PagesVariant = Literal["fp32", "int8", "bin"]


class AclViolationError(PermissionError):
    """A backend returned something the caller may not see. The request must fail."""


@dataclass(frozen=True, slots=True)
class StageHit:
    doc_id: str
    page: int
    score: float
    chunk_id: str = ""


def pages_collection(variant: PagesVariant) -> str:
    return f"pages_{variant}"


class SecuredStore:
    def __init__(
        self, client: QdrantClient, bm25: Bm25Index, *, pages_variant: PagesVariant = "bin"
    ) -> None:
        self._client = client
        self._bm25 = bm25
        self._pages = pages_collection(pages_variant)

    @classmethod
    def connect(
        cls, url: str, api_key: str | None, bm25: Bm25Index, *, pages_variant: PagesVariant = "bin"
    ) -> Self:
        """Open a store without handing the raw client to the caller."""
        client = QdrantClient(url=url, api_key=api_key, timeout=30)
        return cls(client, bm25, pages_variant=pages_variant)

    def search_bm25(self, ctx: AclContext | None, question: str, *, limit: int) -> list[StageHit]:
        acl = AclPredicate.from_context(ctx)
        hits = self._bm25.search(LexicalQuery(text=question, acl=acl, limit=limit))
        return [StageHit(d.doc_id, d.page, score, d.chunk_id) for d, score in hits]

    def search_dense(
        self, ctx: AclContext | None, vector: Sequence[float], *, limit: int
    ) -> list[StageHit]:
        acl = AclPredicate.from_context(ctx)
        response = self._client.query_points(
            collection_name=CHUNKS_COLLECTION,
            query=list(vector),
            using="dense",
            query_filter=acl.to_qdrant(),
            limit=limit,
            with_payload=True,
        )
        return _permitted(acl, response.points)

    def search_visual(
        self, ctx: AclContext | None, multivector: Sequence[Sequence[float]], *, limit: int
    ) -> list[StageHit]:
        """Row-pooled vectors pick candidates through HNSW; full vectors rank them by MaxSim."""
        acl = AclPredicate.from_context(ctx)
        query = [list(row) for row in multivector]
        response = self._client.query_points(
            collection_name=self._pages,
            prefetch=models.Prefetch(
                query=query,
                using="pooled_rows",
                filter=acl.to_qdrant(),
                limit=PREFETCH_LIMIT,
            ),
            query=query,
            using="original",
            query_filter=acl.to_qdrant(),
            search_params=models.SearchParams(
                quantization=models.QuantizationSearchParams(
                    rescore=True, oversampling=OVERSAMPLING
                )
            ),
            limit=limit,
            with_payload=True,
        )
        return _permitted(acl, response.points)


def _permitted(acl: AclPredicate, points: Sequence[Any]) -> list[StageHit]:
    """Second line of defence. It raises instead of dropping, because a foreign hit means the
    filter itself is broken."""
    hits = []
    for point in points:
        payload = point.payload or {}
        if not acl.allows(payload.get("tenant_id", ""), payload.get("allowed_roles", [])):
            raise AclViolationError("backend returned a result outside the access filter")
        hits.append(
            StageHit(payload["doc_id"], payload["page"], point.score, payload.get("chunk_id", ""))
        )
    return hits
