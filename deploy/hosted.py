"""The free-tier demo: the API and the built web app on one address.

Only /v1 and /healthz reach the API, so its metrics stay private. Every /v1 request still passes
through the API's own access middleware.
"""

import os

from permvault_api.main import create_app
from starlette.applications import Starlette
from starlette.datastructures import MutableHeaders
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'self'; "
        "form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class Hosted:
    def __init__(self, api: ASGIApp, web: ASGIApp) -> None:
        self._api = api
        self._web = web

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or path == "/healthz" or path.startswith("/v1/"):
            await self._api(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(HEADERS)
            await send(message)

        await self._web(scope, receive, send_with_headers)


def web_app(folder: str) -> ASGIApp:
    return Starlette(routes=[Mount("/", StaticFiles(directory=folder, html=True))])


def create_hosted_app() -> ASGIApp:
    return Hosted(create_app(), web_app(os.environ.get("PERMVAULT_WEB_DIR", "web")))
