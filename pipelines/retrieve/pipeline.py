"""Hybrid retrieval, fused per page.

BM25 and dense rank chunks and ColQwen2 ranks pages, so each chunk ranking is first reduced to the
best chunk per page. Every stage goes through SecuredStore, and page text is read through
MetadataStore, so access is checked on both paths.
"""

from collections.abc import Sequence

from permvault_core.acl import AclContext
from permvault_core.metadata import MetadataStore
from permvault_core.schemas import (
    Citation,
    Mode,
    SearchHit,
    SearchResponse,
    StageLatency,
    StageName,
    StageScores,
)
from permvault_core.store import SecuredStore, StageHit

from pipelines.retrieve.encoders import DenseEncoder, Reranker, VisualEncoder
from pipelines.retrieve.latency import LatencyTracker
from pipelines.retrieve.rrf import rrf_fuse

CANDIDATES = 50
RERANK_PAGES = 20
CHUNKS_PER_PAGE = 3
TEXTLESS_SLOTS = 2
RRF_K = 60

STAGES: dict[Mode, frozenset[StageName]] = {
    "bm25": frozenset({"bm25"}),
    "dense": frozenset({"dense"}),
    "hybrid": frozenset({"bm25", "dense"}),
    "multimodal": frozenset({"bm25", "dense", "visual", "rerank"}),
}

PageKey = tuple[str, int]


def _key(page: PageKey) -> str:
    return f"{page[0]}:{page[1]:06d}"


def _best_per_page(hits: Sequence[StageHit]) -> dict[PageKey, StageHit]:
    best: dict[PageKey, StageHit] = {}
    for hit in hits:  # already sorted best first
        best.setdefault((hit.doc_id, hit.page), hit)
    return best


class RetrievalPipeline:
    def __init__(
        self,
        store: SecuredStore,
        metadata: MetadataStore,
        dense: DenseEncoder,
        reranker: Reranker,
        visual: VisualEncoder | None = None,
        latency: LatencyTracker | None = None,
    ) -> None:
        self._store = store
        self._metadata = metadata
        self._dense = dense
        self._reranker = reranker
        self._visual = visual
        self._latency = latency or LatencyTracker()

    def search(
        self, ctx: AclContext, question: str, top_k: int = 8, mode: Mode = "multimodal"
    ) -> SearchResponse:
        wanted = STAGES[mode]
        report: list[StageLatency] = []
        raw: dict[StageName, list[StageHit]] = {}

        if "bm25" in wanted:
            with self._latency.stage("bm25", report):
                raw["bm25"] = self._store.search_bm25(ctx, question, limit=CANDIDATES)
        if "dense" in wanted:
            with self._latency.stage("dense", report):
                vector = self._dense.embed_query(question)
                raw["dense"] = self._store.search_dense(ctx, vector, limit=CANDIDATES)
        if "visual" in wanted and self._visual is not None:
            with self._latency.stage("visual", report):
                multivector = self._visual.embed_query(question)
                raw["visual"] = self._store.search_visual(ctx, multivector, limit=CANDIDATES)

        ranked = {stage: _best_per_page(hits) for stage, hits in raw.items()}
        with self._latency.stage("rrf", report):
            names = {_key(p): p for pages in ranked.values() for p in pages}
            fused = [
                (names[key], score)
                for key, score in rrf_fuse(
                    {stage: [_key(p) for p in pages] for stage, pages in ranked.items()}, k=RRF_K
                )
            ]

        rerank = "rerank" in wanted
        candidates = fused[: max(RERANK_PAGES, top_k) if rerank else top_k]
        texts = {page: self._page_chunks(ctx, page, raw) for page, _ in candidates}
        relevance: dict[str, float] = {}
        if rerank:
            with self._latency.stage("rerank", report):
                pairs = [pair for page in texts.values() for pair in page]
                scores = self._reranker.score(question, [t for _, t in pairs]) if pairs else []
                relevance = {c.chunk_id: s for (c, _), s in zip(pairs, scores, strict=True)}

        hits = [
            self._hit(ctx, page, score, texts[page], relevance, ranked)
            for page, score in candidates
        ]
        if rerank:
            hits = _order_reranked(hits, top_k)
        done = {s.stage for s in report}
        every: tuple[StageName, ...] = ("bm25", "dense", "visual", "rrf", "rerank")
        report.extend(StageLatency(stage=s, state="disabled") for s in every if s not in done)
        report.sort(key=lambda s: every.index(s.stage))
        return SearchResponse(hits=hits[:top_k], stages=report)

    def _page_chunks(
        self, ctx: AclContext, page: PageKey, raw: dict[StageName, list[StageHit]]
    ) -> list[tuple[Citation, str]]:
        """Chunks that matched on this page, then others in reading order, a few at most."""
        matched: dict[str, int] = {}
        for hits in raw.values():
            for position, hit in enumerate(hits):
                if (hit.doc_id, hit.page) == page and hit.chunk_id:
                    matched[hit.chunk_id] = min(position, matched.get(hit.chunk_id, position))
        chunks = self._metadata.chunks_for_page(ctx, *page)
        order = sorted(
            range(len(chunks)), key=lambda i: (matched.get(chunks[i][0].chunk_id, CANDIDATES), i)
        )
        return [chunks[i] for i in order[:CHUNKS_PER_PAGE]]

    def _hit(
        self,
        ctx: AclContext,
        page: PageKey,
        rrf: float,
        chunks: list[tuple[Citation, str]],
        relevance: dict[str, float],
        ranked: dict[StageName, dict[PageKey, StageHit]],
    ) -> SearchHit:
        citations = [c for c, _ in chunks]
        if relevance:
            citations.sort(key=lambda c: -relevance[c.chunk_id])
        scores = StageScores(
            rrf=rrf,
            rerank=max((relevance[c.chunk_id] for c in citations), default=None)
            if relevance
            else None,
        )
        for stage, pages in ranked.items():
            if page in pages:
                setattr(scores, stage, pages[page].score)
                setattr(scores, f"{stage}_rank", list(pages).index(page) + 1)
        title = citations[0].title if citations else self._metadata.page(ctx, *page).title
        return SearchHit(doc_id=page[0], title=title, page=page[1], chunks=citations, scores=scores)


def _order_reranked(hits: list[SearchHit], top_k: int) -> list[SearchHit]:
    """The cross-encoder reads text, so a page without any keeps its place by RRF instead."""
    with_text = [h for h in hits if h.scores.rerank is not None]
    with_text.sort(key=lambda h: (-(h.scores.rerank or 0.0), h.doc_id, h.page))
    textless = [h for h in hits if h.scores.rerank is None][: min(TEXTLESS_SLOTS, top_k - 1)]
    return with_text[: top_k - len(textless)] + textless
