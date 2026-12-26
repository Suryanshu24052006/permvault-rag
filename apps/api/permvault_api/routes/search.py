from fastapi import APIRouter
from permvault_core.schemas import QueryRequest, SearchResponse

from permvault_api.services import Acl, Svc

router = APIRouter()


@router.post("/v1/search")
def search(body: QueryRequest, acl: Acl, services: Svc) -> SearchResponse:
    response = services.pipeline.search(acl, body.question, body.top_k, body.mode)
    services.metadata.audit(acl, "/v1/search", "allowed", len(response.hits))
    return response
