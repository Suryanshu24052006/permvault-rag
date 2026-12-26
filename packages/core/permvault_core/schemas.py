"""Models shared by the API, retrieval, agent and evals. Mirrored in apps/web/lib/types.ts."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Mode = Literal["bm25", "dense", "hybrid", "multimodal"]
ChunkKind = Literal["text", "table", "picture"]
AbstainReason = Literal["no_evidence", "budget_exhausted", "invalid_output"]
StageName = Literal["bm25", "dense", "visual", "rrf", "rerank"]
Fraction = Annotated[float, Field(ge=0, le=1)]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    top_k: int = Field(default=8, ge=1, le=20)
    mode: Mode = "multimodal"
    debug: bool = False


class BBox(BaseModel):
    """Fractions of the page, origin at the top left."""

    x0: Fraction
    y0: Fraction
    x1: Fraction
    y1: Fraction

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("box corners are out of order")
        return self


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    page: int
    kind: ChunkKind
    bbox: BBox
    snippet: str


class StageScores(BaseModel):
    """None means the stage did not return this page."""

    bm25: float | None = None
    dense: float | None = None
    visual: float | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    visual_rank: int | None = None
    rrf: float
    rerank: float | None = None


class SearchHit(BaseModel):
    """One page, with its best chunks first."""

    doc_id: str
    title: str
    page: int
    chunks: list[Citation]
    scores: StageScores


class StageLatency(BaseModel):
    stage: StageName
    state: Literal["ran", "disabled"]
    ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    stages: list[StageLatency]


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "abstained"]
    text: str
    citations: list[Citation]
    abstain_reason: AbstainReason | None = None


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    page_count: int


class OutlineEntry(BaseModel):
    heading: str
    page: int


class DocumentOutline(BaseModel):
    doc_id: str
    title: str
    page_count: int
    entries: list[OutlineEntry]


class PageChunk(BaseModel):
    chunk_id: str
    kind: ChunkKind
    text: str
    table_otsl: str | None
    heading_path: str
    bbox: BBox


class PageView(BaseModel):
    doc_id: str
    title: str
    page: int
    page_count: int
    width: float
    height: float
    chunks: list[PageChunk]
