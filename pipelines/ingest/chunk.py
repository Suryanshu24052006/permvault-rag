"""Turn a DoclingDocument into chunks with page boxes."""

from collections.abc import Iterator
from dataclasses import dataclass

from docling_core.types.doc import DoclingDocument, PictureItem, TableItem, TextItem
from docling_core.types.doc.document import ProvenanceItem, SectionHeaderItem, TitleItem
from permvault_core.schemas import BBox, ChunkKind

from pipelines.ingest.bundle import BundleChunk

MAX_CHARS = 1200


@dataclass(slots=True)
class _Piece:
    page: int
    kind: ChunkKind
    text: str
    heading: str
    bbox: BBox
    otsl: str | None = None


def _fraction(value: float) -> float:
    return min(1.0, max(0.0, value))


def page_box(doc: DoclingDocument, prov: ProvenanceItem) -> BBox:
    size = doc.pages[prov.page_no].size
    box = prov.bbox.to_top_left_origin(size.height)
    return BBox(
        x0=_fraction(box.l / size.width),
        y0=_fraction(box.t / size.height),
        x1=_fraction(box.r / size.width),
        y1=_fraction(box.b / size.height),
    )


def split_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Split on lines, then words, so no piece is longer than the limit."""
    pieces: list[str] = []
    current = ""
    for word in text.split(" "):
        while len(word) > limit:
            pieces.extend([current] if current else [])
            pieces.append(word[:limit])
            word, current = word[limit:], ""
        joined = f"{current} {word}" if current else word
        if len(joined) > limit:
            pieces.append(current)
            current = word
        else:
            current = joined
    return [p for p in [*pieces, current] if p.strip()]


def split_oversized(piece: str, limit: int) -> list[str]:
    return [piece] if len(piece) <= limit else split_text(piece, limit)


def split_table(markdown: str, limit: int = MAX_CHARS) -> list[str]:
    """Split by row and repeat the header, so every piece can be read alone."""
    if len(markdown) <= limit:
        return [markdown]
    lines = markdown.splitlines()
    header, rows = "\n".join(lines[:2]), lines[2:]
    pieces, current = [], header
    for row in rows:
        if len(current) + len(row) + 1 > limit and current != header:
            pieces.append(current)
            current = header
        current = f"{current}\n{row}"
    pieces.append(current)
    return [
        part for piece in pieces for part in ([piece] if len(piece) <= limit else split_text(piece))
    ]


def _pieces(doc: DoclingDocument) -> Iterator[_Piece]:
    headings: dict[int, str] = {}
    for item, _ in doc.iterate_items():
        path = " > ".join(headings[level] for level in sorted(headings))
        if isinstance(item, TitleItem | SectionHeaderItem):
            level = getattr(item, "level", 0) if isinstance(item, SectionHeaderItem) else 0
            headings = {k: v for k, v in headings.items() if k < level} | {level: item.text.strip()}
        elif isinstance(item, TableItem) and item.prov:
            otsl = item.export_to_otsl(doc, add_cell_location=False)
            box = page_box(doc, item.prov[0])
            for part in split_table(item.export_to_markdown(doc)):
                yield _Piece(item.prov[0].page_no, "table", part, path, box, otsl)
        elif isinstance(item, PictureItem) and item.prov:
            caption = item.caption_text(doc).strip()
            if caption:
                box = page_box(doc, item.prov[0])
                yield _Piece(item.prov[0].page_no, "picture", caption, path, box)
        elif isinstance(item, TextItem):
            for prov in item.prov:
                # A paragraph that crosses a page break has one entry per page.
                text = item.text if len(item.prov) == 1 else item.text[slice(*prov.charspan)]
                for part in split_text(text.strip()):
                    yield _Piece(prov.page_no, "text", part, path, page_box(doc, prov))


def _union(a: BBox, b: BBox) -> BBox:
    return BBox(x0=min(a.x0, b.x0), y0=min(a.y0, b.y0), x1=max(a.x1, b.x1), y1=max(a.y1, b.y1))


def chunk_document(doc: DoclingDocument, doc_id: str) -> list[BundleChunk]:
    merged: list[_Piece] = []
    for piece in _pieces(doc):
        last = merged[-1] if merged else None
        if (
            last
            and last.kind == piece.kind == "text"
            and (last.page, last.heading) == (piece.page, piece.heading)
            and len(last.text) + len(piece.text) < MAX_CHARS
        ):
            last.text = f"{last.text}\n{piece.text}"
            last.bbox = _union(last.bbox, piece.bbox)
        else:
            merged.append(piece)
    return [
        BundleChunk(
            chunk_id=f"{doc_id}-{i:04d}",
            page=p.page,
            ordinal=i,
            kind=p.kind,
            text=p.text,
            table_otsl=p.otsl,
            heading_path=p.heading,
            bbox=p.bbox,
        )
        for i, p in enumerate(merged)
    ]
