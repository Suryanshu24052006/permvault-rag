import json

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from permvault_api.middleware import problem
from permvault_api.services import Acl, Conf

router = APIRouter()


@router.get("/v1/evals/results")
def results(_: Acl, settings: Conf) -> JSONResponse:
    """Measured results only. Smoke runs are marked as such and are never served."""
    try:
        data = json.loads(settings.results_path.read_text("utf-8"))
    except (FileNotFoundError, ValueError):  # missing, or not valid JSON
        data = None
    if not isinstance(data, dict) or data.get("kind") != "full":
        return problem(404, "results_not_generated", "No full evaluation has been run yet")
    return JSONResponse(data)
