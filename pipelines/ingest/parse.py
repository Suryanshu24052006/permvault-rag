"""PDF or page image -> bundle: DoclingDocument JSON, DocLang XML, page PNGs and bundle.json.

Usage: python -m pipelines.ingest.parse report.pdf --tenant acme --role finance --out data/parsed
"""

import argparse
import hashlib
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

from pipelines.ingest.bundle import Bundle, BundlePage, make_doc_id
from pipelines.ingest.chunk import chunk_document

IMAGE_SCALE = 2.0


def make_converter(*, ocr: bool = True) -> DocumentConverter:
    options = PdfPipelineOptions(
        generate_page_images=True, images_scale=IMAGE_SCALE, do_ocr=ocr, do_table_structure=True
    )
    formats: dict[InputFormat, Any] = {
        InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
    }
    return DocumentConverter(allowed_formats=list(formats), format_options=formats)


def parse_file(
    source: Path,
    *,
    tenant_id: str,
    allowed_roles: Sequence[str],
    out_root: Path,
    title: str | None = None,
    converter: DocumentConverter | None = None,
) -> Path:
    if not tenant_id.strip() or not allowed_roles or not all(r.strip() for r in allowed_roles):
        raise ValueError(f"{source.name} has no tenant or roles; refusing to ingest it")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    doc_id = make_doc_id(tenant_id, digest)
    document = (converter or make_converter()).convert(source).document

    out = out_root / doc_id
    (out / "pages").mkdir(parents=True, exist_ok=True)
    pages = []
    for number, page in sorted(document.pages.items()):
        if page.image is None or page.image.pil_image is None:
            raise RuntimeError(f"{source.name} page {number} was not rendered")
        name = f"pages/{number}.png"
        page.image.pil_image.save(out / name, optimize=True)
        page.image = None  # the PNG is the copy we keep
        pages.append(
            BundlePage(page=number, width=page.size.width, height=page.size.height, image=name)
        )

    document.save_as_json(out / "document.json")
    document.save_as_doclang(out / "document.dclg.xml")
    bundle = Bundle(
        doc_id=doc_id,
        tenant_id=tenant_id,
        allowed_roles=sorted(allowed_roles),
        title=title or source.stem,
        source_sha256=digest,
        parser_version=f"docling {version('docling')}",
        pages=pages,
        chunks=chunk_document(document, doc_id),
    )
    (out / "bundle.json").write_text(
        bundle.model_dump_json(indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--role", action="append", required=True)
    parser.add_argument("--out", type=Path, default=Path("data/parsed"))
    args = parser.parse_args()
    converter = make_converter()
    for source in args.source:
        out = parse_file(
            source,
            tenant_id=args.tenant,
            allowed_roles=args.role,
            out_root=args.out,
            converter=converter,
        )
        print(out)


if __name__ == "__main__":
    main()
