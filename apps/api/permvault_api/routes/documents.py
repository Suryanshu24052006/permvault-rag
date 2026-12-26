from typing import Annotated

from fastapi import APIRouter, Path
from fastapi.responses import FileResponse
from permvault_core.schemas import DocumentOutline, DocumentSummary, PageView

from permvault_api.services import Acl, Svc

router = APIRouter(prefix="/v1/documents")
DocId = Annotated[str, Path(max_length=64)]
PageNumber = Annotated[int, Path(ge=1, le=100_000)]


@router.get("")
def list_documents(acl: Acl, services: Svc) -> list[DocumentSummary]:
    return services.metadata.list_documents(acl)


@router.get("/{doc_id}/outline")
def outline(doc_id: DocId, acl: Acl, services: Svc) -> DocumentOutline:
    return services.metadata.outline(acl, doc_id)


@router.get("/{doc_id}/pages/{page}")
def page_view(doc_id: DocId, page: PageNumber, acl: Acl, services: Svc) -> PageView:
    return services.metadata.page(acl, doc_id, page)


@router.get("/{doc_id}/pages/{page}/image")
def page_image(doc_id: DocId, page: PageNumber, acl: Acl, services: Svc) -> FileResponse:
    path = services.metadata.page_image_path(acl, doc_id, page)
    services.metadata.audit(acl, "/v1/documents/page/image", "allowed", 1)
    # no-store: after a role switch the browser must not show a page from its cache.
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})
