import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from permvault_core.acl import MissingAclError
from permvault_core.metadata import NotVisibleError
from permvault_core.store import AclViolationError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from permvault_api.metrics import Metrics
from permvault_api.middleware import AclMiddleware, problem
from permvault_api.routes import demo, documents, evals, query, search
from permvault_api.services import Services, build_services
from permvault_api.settings import Settings

log = logging.getLogger("permvault")


def create_app(
    settings: Settings | None = None,
    make_services: Callable[[Settings, Metrics], Services] = build_services,
) -> FastAPI:
    settings = settings or Settings.from_env()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = make_services(settings, metrics)
        yield

    app = FastAPI(
        title="PermVault-RAG", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    app.state.settings = settings
    app.state.metrics = metrics
    app.add_middleware(AclMiddleware, settings=settings, metrics=metrics)
    # Added last, so it runs first and its headers also reach 401 and 403 responses.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.web_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )
    for module in (query, search, documents, evals):
        app.include_router(module.router)
    if settings.demo:
        app.include_router(demo.router)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(NotVisibleError)
    def not_visible(_: Request, __: NotVisibleError) -> JSONResponse:
        return problem(404, "not_found", "No such document or page")

    @app.exception_handler(MissingAclError)
    def missing_acl(_: Request, __: MissingAclError) -> JSONResponse:
        metrics.denials.labels("no_context").inc()
        return problem(403, "forbidden", "The token has no tenant or roles")

    @app.exception_handler(AclViolationError)
    def violation(_: Request, __: AclViolationError) -> JSONResponse:
        metrics.denials.labels("backend_violation").inc()
        log.critical("a backend returned a result outside the access filter")
        return problem(500, "internal", "The request could not be completed")

    @app.exception_handler(RequestValidationError)
    def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = sorted({str(e["loc"][-1]) for e in exc.errors()})
        return problem(422, "invalid_request", f"Check these fields: {', '.join(fields)}")

    @app.exception_handler(Exception)
    def unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled %s", type(exc).__name__)
        return problem(500, "internal", "The request could not be completed")

    return app
