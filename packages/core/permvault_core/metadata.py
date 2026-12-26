"""SQLite metadata. Every read takes an AclContext; a hidden document looks like a missing one."""

import json
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from permvault_core.acl import AclContext, AclPredicate
from permvault_core.bm25 import LexicalDoc
from permvault_core.schemas import (
    BBox,
    Citation,
    DocumentOutline,
    DocumentSummary,
    OutlineEntry,
    PageChunk,
    PageView,
)

SNIPPET_CHARS = 1500  # longer than any chunk, so a snippet is the whole chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL CHECK (tenant_id <> ''),
  title TEXT NOT NULL,
  source_sha256 TEXT NOT NULL,
  page_count INTEGER NOT NULL,
  parser_version TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_tenant ON documents(tenant_id);
CREATE TABLE IF NOT EXISTS document_roles (
  doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK (role <> ''),
  PRIMARY KEY (doc_id, role)
);
CREATE TABLE IF NOT EXISTS pages (
  doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  page INTEGER NOT NULL,
  width REAL NOT NULL,
  height REAL NOT NULL,
  image_path TEXT NOT NULL,
  PRIMARY KEY (doc_id, page)
);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  page INTEGER NOT NULL,
  ordinal INTEGER NOT NULL,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  table_otsl TEXT,
  heading_path TEXT NOT NULL,
  x0 REAL NOT NULL, y0 REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_page ON chunks(doc_id, page, ordinal);
CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY,
  ts REAL NOT NULL,
  tenant_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  route TEXT NOT NULL,
  decision TEXT NOT NULL,
  result_count INTEGER
);
"""


class NotVisibleError(LookupError):
    """The document or page is missing, or the caller may not see it. Callers cannot tell which."""


@dataclass(frozen=True, slots=True)
class PageRecord:
    page: int
    width: float
    height: float
    image_path: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    chunk_id: str
    page: int
    ordinal: int
    kind: str
    text: str
    table_otsl: str | None
    heading_path: str
    bbox: BBox


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    doc_id: str
    tenant_id: str
    allowed_roles: frozenset[str]
    title: str
    source_sha256: str
    parser_version: str
    pages: Sequence[PageRecord]
    chunks: Sequence[ChunkRecord]


def _bbox(row: sqlite3.Row) -> BBox:
    return BBox(x0=row["x0"], y0=row["y0"], x1=row["x1"], y1=row["y1"])


# Constant SQL: roles travel as one JSON parameter, so no query text is ever assembled.
_LIST_VISIBLE = """
SELECT d.doc_id, d.title, d.page_count FROM documents d
WHERE d.tenant_id = :tenant AND EXISTS (
  SELECT 1 FROM document_roles r
  WHERE r.doc_id = d.doc_id AND r.role IN (SELECT value FROM json_each(:roles)))
ORDER BY d.title, d.doc_id
"""
_ONE_VISIBLE = """
SELECT d.doc_id, d.title, d.page_count FROM documents d
WHERE d.doc_id = :doc_id AND d.tenant_id = :tenant AND EXISTS (
  SELECT 1 FROM document_roles r
  WHERE r.doc_id = d.doc_id AND r.role IN (SELECT value FROM json_each(:roles)))
"""


def _acl_params(ctx: AclContext | None) -> dict[str, str]:
    acl = AclPredicate.from_context(ctx)
    return {"tenant": acl.tenant_id, "roles": json.dumps(sorted(acl.roles))}


class MetadataStore:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _cursor(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._db:
            yield self._db

    # --- writes, used by ingestion ---------------------------------------------------------

    def replace_document(self, doc: DocumentRecord) -> None:
        if not doc.allowed_roles or not all(r.strip() for r in doc.allowed_roles):
            raise ValueError(f"document {doc.doc_id} has no roles; refusing to ingest it")
        with self._cursor() as db:
            db.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))
            db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                (
                    doc.doc_id,
                    doc.tenant_id,
                    doc.title,
                    doc.source_sha256,
                    len(doc.pages),
                    doc.parser_version,
                    time.time(),
                ),
            )
            db.executemany(
                "INSERT INTO document_roles VALUES (?,?)",
                [(doc.doc_id, role) for role in sorted(doc.allowed_roles)],
            )
            db.executemany(
                "INSERT INTO pages VALUES (?,?,?,?,?)",
                [(doc.doc_id, p.page, p.width, p.height, p.image_path) for p in doc.pages],
            )
            db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        c.chunk_id,
                        doc.doc_id,
                        c.page,
                        c.ordinal,
                        c.kind,
                        c.text,
                        c.table_otsl,
                        c.heading_path,
                        c.bbox.x0,
                        c.bbox.y0,
                        c.bbox.x1,
                        c.bbox.y1,
                    )
                    for c in doc.chunks
                ],
            )

    def lexical_docs(self) -> list[LexicalDoc]:
        """Every chunk with its access labels, to build the BM25 index at start-up."""
        with self._cursor() as db:
            roles: dict[str, set[str]] = {}
            for row in db.execute("SELECT doc_id, role FROM document_roles"):
                roles.setdefault(row["doc_id"], set()).add(row["role"])
            return [
                LexicalDoc(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    page=row["page"],
                    tenant_id=row["tenant_id"],
                    allowed_roles=frozenset(roles.get(row["doc_id"], ())),
                    text=row["text"],
                )
                for row in db.execute(
                    "SELECT c.chunk_id, c.doc_id, c.page, d.tenant_id, "
                    "d.title || char(10) || c.heading_path || char(10) || c.text AS text "
                    "FROM chunks c JOIN documents d USING (doc_id)"
                )
            ]

    # --- reads, always scoped ----------------------------------------------------------------

    def list_documents(self, ctx: AclContext | None) -> list[DocumentSummary]:
        with self._cursor() as db:
            rows = db.execute(_LIST_VISIBLE, _acl_params(ctx)).fetchall()
        return [DocumentSummary(**dict(row)) for row in rows]

    def _document(self, ctx: AclContext | None, doc_id: str) -> DocumentSummary:
        with self._cursor() as db:
            row = db.execute(_ONE_VISIBLE, {**_acl_params(ctx), "doc_id": doc_id}).fetchone()
        if row is None:
            raise NotVisibleError("not found")
        return DocumentSummary(**dict(row))

    def outline(self, ctx: AclContext | None, doc_id: str) -> DocumentOutline:
        doc = self._document(ctx, doc_id)
        with self._cursor() as db:
            rows = db.execute(
                "SELECT heading_path, MIN(page) AS page, MIN(page * 100000 + ordinal) AS pos "
                "FROM chunks WHERE doc_id = ? AND heading_path <> '' "
                "GROUP BY heading_path ORDER BY pos",
                (doc_id,),
            ).fetchall()
        entries = [OutlineEntry(heading=r["heading_path"], page=r["page"]) for r in rows]
        return DocumentOutline(**doc.model_dump(), entries=entries)

    def page(self, ctx: AclContext | None, doc_id: str, page: int) -> PageView:
        doc = self._document(ctx, doc_id)
        with self._cursor() as db:
            size = db.execute(
                "SELECT width, height FROM pages WHERE doc_id = ? AND page = ?", (doc_id, page)
            ).fetchone()
            rows = db.execute(
                "SELECT * FROM chunks WHERE doc_id = ? AND page = ? ORDER BY ordinal",
                (doc_id, page),
            ).fetchall()
        if size is None:
            raise NotVisibleError("not found")
        chunks = [
            PageChunk(
                chunk_id=r["chunk_id"],
                kind=r["kind"],
                text=r["text"],
                table_otsl=r["table_otsl"],
                heading_path=r["heading_path"],
                bbox=_bbox(r),
            )
            for r in rows
        ]
        return PageView(
            **doc.model_dump(), page=page, width=size["width"], height=size["height"], chunks=chunks
        )

    def page_image_path(self, ctx: AclContext | None, doc_id: str, page: int) -> str:
        self._document(ctx, doc_id)
        with self._cursor() as db:
            row = db.execute(
                "SELECT image_path FROM pages WHERE doc_id = ? AND page = ?", (doc_id, page)
            ).fetchone()
        if row is None:
            raise NotVisibleError("not found")
        return str(row["image_path"])

    def chunks_for_page(
        self, ctx: AclContext | None, doc_id: str, page: int
    ) -> list[tuple[Citation, str]]:
        """Each chunk on a page as a citation, with its full text."""
        view = self.page(ctx, doc_id, page)
        return [
            (
                Citation(
                    chunk_id=c.chunk_id,
                    doc_id=doc_id,
                    title=view.title,
                    page=page,
                    kind=c.kind,
                    bbox=c.bbox,
                    snippet=c.text[:SNIPPET_CHARS],
                ),
                c.text,
            )
            for c in view.chunks
        ]

    # --- audit -------------------------------------------------------------------------------

    def audit(self, ctx: AclContext, route: str, decision: str, count: int | None = None) -> None:
        """Question text is never stored."""
        with self._cursor() as db:
            db.execute(
                "INSERT INTO audit_log (ts, tenant_id, user_id, route, decision, result_count) "
                "VALUES (?,?,?,?,?,?)",
                (time.time(), ctx.tenant_id, ctx.user_id, route, decision, count),
            )
