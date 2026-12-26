"""Every request needs a verified tenant and role before a route can run.

Plain ASGI rather than BaseHTTPMiddleware, so that streamed answers are not buffered and a client
that disconnects cancels the work.
"""

from permvault_core.acl import AclContext, MissingAclError
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from permvault_api.auth import InvalidTokenError, verify_token
from permvault_api.metrics import Metrics
from permvault_api.settings import Settings

MAX_BODY_BYTES = 16_384
PUBLIC_PATHS = frozenset({"/healthz", "/metrics"})
DEMO_TOKEN_PATH = "/v1/demo/token"  # noqa: S105 - a path


def problem(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"code": code, "message": message}, status_code=status)


class AclMiddleware:
    def __init__(self, app: ASGIApp, settings: Settings, metrics: Metrics) -> None:
        self._app = app
        self._settings = settings
        self._metrics = metrics
        self._public = PUBLIC_PATHS | ({DEMO_TOKEN_PATH} if settings.demo else set())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            raise RuntimeError("only HTTP is supported")

        status = 500

        async def send_and_note(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            refusal = self._check(scope)
            await (refusal or self._app)(scope, receive, send_and_note)
        finally:
            # The template, never the raw path: that would put document ids in a label.
            route = getattr(scope.get("route"), "path", "unmatched")
            self._metrics.requests.labels(route, str(status)).inc()

    def _check(self, scope: Scope) -> JSONResponse | None:
        headers = Headers(scope=scope)
        if scope["method"] in {"POST", "PUT", "PATCH"}:
            length = headers.get("content-length", "")
            if not length.isdigit():
                return problem(411, "length_required", "Content-Length is required")
            if int(length) > MAX_BODY_BYTES:
                return problem(413, "too_large", "The request is too large")
        if scope["path"] in self._public:
            return None

        scheme, _, token = headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            self._metrics.denials.labels("no_token").inc()
            return problem(401, "unauthenticated", "A bearer token is required")
        try:
            claims = verify_token(token.strip(), self._settings)
        except InvalidTokenError:
            self._metrics.denials.labels("bad_token").inc()
            return problem(401, "unauthenticated", "The token is invalid or has expired")
        try:
            acl = AclContext.from_claims(claims)
        except MissingAclError:
            self._metrics.denials.labels("missing_claims").inc()
            return problem(403, "forbidden", "The token has no tenant or roles")
        scope.setdefault("state", {})["acl"] = acl
        return None
