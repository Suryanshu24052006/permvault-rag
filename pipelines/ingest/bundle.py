"""The on-disk result of parsing one PDF, and the input to indexing."""

import hashlib
from pathlib import Path
from typing import Annotated

from permvault_core.schemas import BBox, ChunkKind
from pydantic import BaseModel, Field, StringConstraints

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BundlePage(BaseModel):
    page: int
    width: float
    height: float
    image: str


class BundleChunk(BaseModel):
    chunk_id: str
    page: int
    ordinal: int
    kind: ChunkKind
    text: str
    table_otsl: str | None = None
    heading_path: str = ""
    bbox: BBox


class Bundle(BaseModel):
    doc_id: str
    tenant_id: NonBlank
    allowed_roles: Annotated[list[NonBlank], Field(min_length=1)]
    title: NonBlank
    source_sha256: str
    parser_version: str
    pages: list[BundlePage]
    chunks: list[BundleChunk]


def make_doc_id(tenant_id: str, source_sha256: str) -> str:
    """Tenant-scoped, so the same file in two tenants is never deduplicated across them."""
    return hashlib.sha256(f"{tenant_id}\x00{source_sha256}".encode()).hexdigest()[:16]


def load_bundles(root: Path) -> list[tuple[Path, Bundle]]:
    return [
        (path.parent, Bundle.model_validate_json(path.read_text("utf-8")))
        for path in sorted(root.glob("*/bundle.json"))
    ]
